// 最小复现：哪种 kernel 写法会让驱动自动抬高 cudaLimitStackSize（实测引擎里 1024 -> 14608，预留约 3.4 GB）。
// 每个用例：先把上限设回 1024，发射一次，读上限与空闲显存。
// nvcc -O3 -arch=sm_120a -std=c++17 stack_repro.cu -o stack_repro
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

__device__ __forceinline__ unsigned sm_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }

__global__ void k_trivial(float* o) { o[threadIdx.x] = 1.f; }

__global__ void k_mbar_wait(float* o) {
    __shared__ uint64_t bar;
    if (threadIdx.x == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sm_addr(&bar)) : "memory");
    __syncthreads();
    if (threadIdx.x == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sm_addr(&bar)) : "memory");
    asm volatile("{ .reg .pred p; Lw: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra Lw; }"
                 :: "r"(sm_addr(&bar)), "r"(0) : "memory");
    o[threadIdx.x] = 2.f;
}

__global__ void k_bulk(const uint8_t* src, float* o) {
    extern __shared__ __align__(128) uint8_t buf[];
    __shared__ uint64_t bar;
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sm_addr(&bar)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sm_addr(&bar)), "r"(4096) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(sm_addr(buf)), "l"(src), "r"(4096), "r"(sm_addr(&bar)) : "memory");
    }
    asm volatile("{ .reg .pred p; Lw: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra Lw; }"
                 :: "r"(sm_addr(&bar)), "r"(0) : "memory");
    o[threadIdx.x] = buf[threadIdx.x];
}

__global__ void k_bulk_cta(const uint8_t* src, float* o) {   // 目的地写 shared::cta（PTX 8.6+）
    extern __shared__ __align__(128) uint8_t buf[];
    __shared__ uint64_t bar;
    if (threadIdx.x == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sm_addr(&bar)) : "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sm_addr(&bar)), "r"(4096) : "memory");
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(sm_addr(buf)), "l"(src), "r"(4096), "r"(sm_addr(&bar)) : "memory");
    }
    asm volatile("{ .reg .pred p; Lw: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra Lw; }"
                 :: "r"(sm_addr(&bar)), "r"(0) : "memory");
    o[threadIdx.x] = buf[threadIdx.x];
}

__global__ void k_bulk_cta_fence(const uint8_t* src, float* o) {   // bulk_cta + fence.mbarrier_init.release.cluster（引擎同款）
    extern __shared__ __align__(128) uint8_t buf[];
    __shared__ uint64_t bar;
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sm_addr(&bar)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sm_addr(&bar)), "r"(4096) : "memory");
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(sm_addr(buf)), "l"(src), "r"(4096), "r"(sm_addr(&bar)) : "memory");
    }
    asm volatile("{ .reg .pred p; Lw: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra Lw; }"
                 :: "r"(sm_addr(&bar)), "r"(0) : "memory");
    o[threadIdx.x] = buf[threadIdx.x];
}

__global__ void k_pdl(float* o) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    o[threadIdx.x] = 3.f;
}

__global__ void k_bigsmem(float* o) {
    extern __shared__ float sm[];
    sm[threadIdx.x] = threadIdx.x;
    __syncthreads();
    o[threadIdx.x] = sm[255 - threadIdx.x];
}

__device__ __noinline__ float noinl(float x) { return expf(x) / (1.f + x); }
__global__ void k_call(float* o) { o[threadIdx.x] = noinl(o[threadIdx.x]); }

__global__ void k_prefetch(const uint8_t* src, float* o) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(src + threadIdx.x * 128));
    o[threadIdx.x] = 4.f;
}

int main() {
    float* o; uint8_t* src;
    CK(cudaMalloc(&o, 4096)); CK(cudaMalloc(&src, 1 << 20)); CK(cudaMemset(src, 1, 1 << 20));
    auto report = [&](const char* name) -> int {
        CK(cudaDeviceSynchronize());
        size_t st = 0, fr = 0, tot = 0;
        CK(cudaDeviceGetLimit(&st, cudaLimitStackSize)); CK(cudaMemGetInfo(&fr, &tot));
        std::printf("%-14s stack %6zu  free %zu MiB\n", name, st, fr >> 20);
        CK(cudaDeviceSetLimit(cudaLimitStackSize, 1024));
        return 0;
    };
    CK(cudaDeviceSetLimit(cudaLimitStackSize, 1024));
    report("start");
    k_trivial<<<1, 256>>>(o); report("trivial");
    k_mbar_wait<<<1, 256>>>(o); report("mbar_wait");
    k_bulk<<<1, 256, 8192>>>(src, o); report("bulk_cluster");
    k_bulk_cta<<<1, 256, 8192>>>(src, o); report("bulk_cta");
    k_bulk_cta_fence<<<1, 256, 8192>>>(src, o); report("bulk_cta_fence");
    {
        cudaLaunchConfig_t cfg = {}; cfg.gridDim = 1; cfg.blockDim = 256;
        cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1; cfg.attrs = at; cfg.numAttrs = 1;
        CK(cudaLaunchKernelEx(&cfg, k_pdl, o)); report("pdl");
    }
    CK(cudaFuncSetAttribute(k_bigsmem, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
    k_bigsmem<<<1, 256, 64 * 1024>>>(o); report("bigsmem64k");
    k_call<<<1, 256>>>(o); report("noinline_call");
    k_prefetch<<<1, 256>>>(src, o); report("prefetch");
    k_bulk<<<170 * 4, 256, 8192>>>(src, o); report("bulk_cluster*680");
    return 0;
}
