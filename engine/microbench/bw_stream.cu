// M0 带宽微基准：把 shard1 整个读进显存（GGUF 原始布局），按 weight_manifest.py 的清单
// 模拟一个 token 的权重流，测几种读法的有效带宽。
//
//   lsu       持久化网格，16B 向量读（ld.global.nc），区段之间不同步            —— 纯带宽上界
//   lsu_sync  同上，但每个区段后做一次全网格屏障                               —— 逐相位依赖、无预取
//   tma       每 CTA 一个 producer 线程用 cp.async.bulk 把块流进 smem 环，      —— Opus 方案的 loader warp
//             consumer warp 从 smem 读；区段之间 consumer 做全网格屏障，
//             producer 不等屏障（权重与激活无关，可以跨相位预取）
//
// 用法: bw_stream <shard1.gguf> <manifest.txt> [passes=20] [chunk_kb=16] [stages=4]
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <string>
#include <algorithm>
#include <fstream>
#include <sstream>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

struct Region { uint64_t off, nbytes; int phase; };
struct Chunk  { uint64_t off; uint32_t nbytes; uint32_t region; };

// ---------------------------------------------------------------- grid barrier (所有 CTA 常驻)
__device__ __forceinline__ void grid_barrier(unsigned* ctr, unsigned nblocks, unsigned& epoch) {
    // 调用前 CTA 内已同步；由一个线程代表本 CTA
    epoch += 1;
    __threadfence();
    atomicAdd(ctr, 1u);
    const unsigned target = epoch * nblocks;
    while (true) {
        unsigned v;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr));
        if (v >= target) break;
        __nanosleep(32);
    }
}

// ---------------------------------------------------------------- LSU
template <bool SYNC>
__global__ void __launch_bounds__(512) lsu_kernel(const uint8_t* __restrict__ base, const Region* __restrict__ regs,
                                                  int nregs, unsigned* ctr, unsigned long long* sink) {
    uint4 acc = make_uint4(0, 0, 0, 0);
    unsigned epoch = 0;
    const uint64_t gtid = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t gthreads = (uint64_t) gridDim.x * blockDim.x;
    for (int r = 0; r < nregs; ++r) {
        const uint4* p = (const uint4*) (base + regs[r].off);
        const uint64_t n16 = regs[r].nbytes / 16;
        for (uint64_t i = gtid; i < n16; i += gthreads) {
            uint4 v;
            asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i));
            acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
        }
        if (SYNC && (r + 1 == nregs || regs[r + 1].phase != regs[r].phase)) {
            __syncthreads();
            if (threadIdx.x == 0) grid_barrier(ctr, gridDim.x, epoch);
            __syncthreads();
        }
    }
    const unsigned long long x = (unsigned long long) (acc.x ^ acc.y ^ acc.z ^ acc.w);
    if (x == 0x123456789abcdefULL) atomicAdd(sink, x);  // 防止被优化掉
}

// ---------------------------------------------------------------- TMA (cp.async.bulk + mbarrier)
__device__ __forceinline__ void mbar_init(uint64_t* bar, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"((unsigned) __cvta_generic_to_shared(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"((unsigned) __cvta_generic_to_shared(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"((unsigned) __cvta_generic_to_shared(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, unsigned parity) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(bar);
    asm volatile(
        "{\n .reg .pred p;\n"
        "W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        " @!p bra W;\n}\n" :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, unsigned bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(bytes),
                    "r"((unsigned) __cvta_generic_to_shared(bar)) : "memory");
}

// chunks 已按 (region, 块序) 排好；CTA b 处理 chunk 下标 ≡ b (mod grid) 的那些。
// region_end[b*nregs + r] = 本 CTA 在 region r 的最后一个本地序号+1（用于 consumer 在区段末尾做屏障）。
template <int CONSUMER_WARPS>
__global__ void __launch_bounds__(32 * (CONSUMER_WARPS + 1)) tma_kernel(
        const uint8_t* __restrict__ base, const Chunk* __restrict__ chunks, int nchunks, int nregs,
        int chunk_bytes, int stages, unsigned* ctr, unsigned long long* sink, int do_sync) {
    extern __shared__ __align__(128) uint8_t smem[];
    uint64_t* full  = (uint64_t*) smem;
    uint64_t* empty = full + stages;
    uint8_t*  ring  = smem + 128;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (threadIdx.x == 0) {
        for (int s = 0; s < stages; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], CONSUMER_WARPS); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int G = gridDim.x, b = blockIdx.x;
    if (warp == 0) {                    // producer
        if (lane == 0) {
            int it = 0;
            for (int c = b; c < nchunks; c += G, ++it) {
                const int s = it % stages; const unsigned ph = (it / stages) & 1;
                if (it >= stages) mbar_wait(&empty[s], ph ^ 1);
                mbar_expect_tx(&full[s], chunks[c].nbytes);
                bulk_g2s(ring + (size_t) s * chunk_bytes, base + chunks[c].off, chunks[c].nbytes, &full[s]);
            }
        }
        return;
    }
    // consumers
    uint32_t acc = 0; unsigned epoch = 0; int it = 0; int cur_region = 0;
    const int ctid = threadIdx.x - 32, cthreads = 32 * CONSUMER_WARPS;
    for (int c = b; c < nchunks; c += G, ++it) {
        const int reg = chunks[c].region;
        while (do_sync && cur_region < reg) {  // 本 CTA 已越过一个区段边界 -> 全网格屏障
            asm volatile("bar.sync 1, %0;" :: "r"(cthreads));
            if (ctid == 0) grid_barrier(ctr, G, epoch);
            asm volatile("bar.sync 1, %0;" :: "r"(cthreads));
            ++cur_region;
        }
        const int s = it % stages; const unsigned ph = (it / stages) & 1;
        mbar_wait(&full[s], ph);
        const uint4* p = (const uint4*) (ring + (size_t) s * chunk_bytes);
        const int n16 = chunks[c].nbytes / 16;
        for (int i = ctid; i < n16; i += cthreads) { uint4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[s]);
    }
    while (do_sync && cur_region < nregs - 1) {  // 补齐剩余边界，保证所有 CTA 屏障次数一致
        asm volatile("bar.sync 1, %0;" :: "r"(cthreads));
        if (ctid == 0) grid_barrier(ctr, G, epoch);
        asm volatile("bar.sync 1, %0;" :: "r"(cthreads));
        ++cur_region;
    }
    if (acc == 0x9e3779b9u) atomicAdd(sink, 1ull);
}

// ---------------------------------------------------------------- host
int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s shard1.gguf manifest.txt [passes] [chunk_kb] [stages]\n", argv[0]); return 1; }
    const int passes = argc > 3 ? std::atoi(argv[3]) : 20;
    const int chunk_bytes = (argc > 4 ? std::atoi(argv[4]) : 16) * 1024;
    const int stages = argc > 5 ? std::atoi(argv[5]) : 4;

    std::vector<Region> regs;
    { std::ifstream f(argv[2]); std::string line; while (std::getline(f, line)) {
        std::istringstream ss(line); Region r; std::string n, ph; ss >> r.off >> r.nbytes >> n >> ph;
        static std::string last; static int pid = -1; if (ph != last) { ++pid; last = ph; } r.phase = pid;
        r.nbytes &= ~15ull; if (r.nbytes) regs.push_back(r); } }
    const int nphases = regs.empty() ? 0 : regs.back().phase + 1;
    uint64_t total = 0, maxend = 0;
    for (auto& r : regs) { total += r.nbytes; maxend = std::max(maxend, r.off + r.nbytes); }

    // 读整个文件到显存（GGUF 原始布局）
    FILE* fp = std::fopen(argv[1], "rb"); if (!fp) { perror("open"); return 1; }
    std::fseek(fp, 0, SEEK_END); const uint64_t fsize = (uint64_t) ftello(fp); std::fseek(fp, 0, SEEK_SET);
    uint8_t* dbase; CK(cudaMalloc(&dbase, fsize));
    const size_t CH = 256ull << 20; uint8_t* h; CK(cudaMallocHost(&h, CH));
    for (uint64_t o = 0; o < fsize; o += CH) {
        const size_t n = std::fread(h, 1, std::min<uint64_t>(CH, fsize - o), fp);
        CK(cudaMemcpy(dbase + o, h, n, cudaMemcpyHostToDevice));
    }
    std::fclose(fp); CK(cudaFreeHost(h));
    if (maxend > fsize) { std::fprintf(stderr, "manifest past file end\n"); return 1; }

    int dev = 0, nsm = 0; CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("%s, %d SMs, L2 %d MB | file %.2f GB | per-token set: %zu regions, %d phases, %.3f GB | passes %d\n",
                prop.name, nsm, prop.l2CacheSize >> 20, fsize / 1e9, regs.size(), nphases, total / 1e9, passes);

    Region* dregs; CK(cudaMalloc(&dregs, regs.size() * sizeof(Region)));
    CK(cudaMemcpy(dregs, regs.data(), regs.size() * sizeof(Region), cudaMemcpyHostToDevice));
    std::vector<Chunk> chunks;
    for (uint32_t ri = 0; ri < regs.size(); ++ri)
        for (uint64_t o = 0; o < regs[ri].nbytes; o += chunk_bytes)
            chunks.push_back({regs[ri].off + o, (uint32_t) std::min<uint64_t>(chunk_bytes, regs[ri].nbytes - o), (uint32_t) regs[ri].phase});
    Chunk* dch; CK(cudaMalloc(&dch, chunks.size() * sizeof(Chunk)));
    CK(cudaMemcpy(dch, chunks.data(), chunks.size() * sizeof(Chunk), cudaMemcpyHostToDevice));
    unsigned* ctr; unsigned long long* sink; CK(cudaMalloc(&ctr, 4)); CK(cudaMalloc(&sink, 8));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    auto run = [&](const char* name, auto launch) {
        std::vector<float> ms;
        for (int p = 0; p < passes + 2; ++p) {
            CK(cudaMemset(ctr, 0, 4));
            CK(cudaEventRecord(e0)); launch(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            CK(cudaGetLastError());
            float t; CK(cudaEventElapsedTime(&t, e0, e1)); if (p >= 2) ms.push_back(t);
        }
        std::sort(ms.begin(), ms.end());
        const float med = ms[ms.size() / 2];
        std::printf("%-28s median %.3f ms  -> %7.1f GB/s  (min %.3f ms)  ~%.0f tok/s if weight-bound\n",
                    name, med, total / (med * 1e6), ms.front(), 1000.0 / med);
    };

    for (int bpsm : {1, 2}) {
        for (int thr : {256, 512}) {
            char nm[64];
            std::snprintf(nm, sizeof nm, "lsu      grid=%dx%d thr=%d", nsm, bpsm, thr);
            run(nm, [&] { lsu_kernel<false><<<nsm * bpsm, thr>>>(dbase, dregs, (int) regs.size(), ctr, sink); });
            std::snprintf(nm, sizeof nm, "lsu_sync grid=%dx%d thr=%d", nsm, bpsm, thr);
            run(nm, [&] { lsu_kernel<true><<<nsm * bpsm, thr>>>(dbase, dregs, (int) regs.size(), ctr, sink); });
        }
    }
    const size_t smem = 128 + (size_t) stages * chunk_bytes;
    CK(cudaFuncSetAttribute(tma_kernel<7>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
    for (int sync : {0, 1}) {
        char nm[64];
        std::snprintf(nm, sizeof nm, "tma%s %dKBx%d grid=%d", sync ? "_sync" : "     ", chunk_bytes / 1024, stages, nsm);
        run(nm, [&] { tma_kernel<7><<<nsm, 256, smem>>>(dbase, dch, (int) chunks.size(), nphases,
                                                         chunk_bytes, stages, ctr, sink, sync); });
    }
    return 0;
}
