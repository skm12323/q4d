// PCIe 主机→显卡带宽：cudaMemcpyAsync（pinned）与 kernel 直接读映射的 pinned 主机内存（零拷贝），
// 后者再按"随机 8 KiB 块"读（模拟每步只补缓存未命中的 KV 池）。nvcc -O3 -arch=sm_120a pcie_bw.cu -o pcie_bw
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <random>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

__global__ void k_read_seq(const uint4* src, size_t n, uint4* sink) {
    uint4 acc = {0, 0, 0, 0};
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = src[i]; acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if (acc.x == 0x12345678) sink[0] = acc;
}
// 每个 block 读一个 8 KiB 块（idx[blockIdx.x] 指定），写进显存的连续位置（像把未命中池拷进缓存）
__global__ void k_read_blocks(const uint4* src, const int* idx, uint4* dst) {
    const uint4* s = src + (size_t) idx[blockIdx.x] * 512;
    uint4* d = dst + (size_t) blockIdx.x * 512;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) d[i] = s[i];
}
int main() {
    const size_t BYTES = 1ull << 30;
    void* h; CK(cudaHostAlloc(&h, BYTES, cudaHostAllocMapped));
    for (size_t i = 0; i < BYTES / 8; ++i) ((uint64_t*) h)[i] = i;
    void* hd; CK(cudaHostGetDevicePointer(&hd, h, 0));
    void* d; CK(cudaMalloc(&d, BYTES));
    uint4* sink; CK(cudaMalloc(&sink, 64));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    float ms;
    for (size_t sz : {1ull << 20, 8ull << 20, 64ull << 20, 1ull << 30}) {
        CK(cudaMemcpy(d, h, sz, cudaMemcpyHostToDevice));
        CK(cudaEventRecord(a)); for (int r = 0; r < 5; ++r) CK(cudaMemcpyAsync(d, h, sz, cudaMemcpyHostToDevice)); CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&ms, a, b));
        std::printf("memcpy H2D %6zu MiB: %.1f GB/s\n", sz >> 20, 5.0 * sz / (ms * 1e6));
    }
    for (int grid : {170, 680, 2720}) {
        k_read_seq<<<grid, 256>>>((const uint4*) hd, BYTES / 16, sink); CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(a)); k_read_seq<<<grid, 256>>>((const uint4*) hd, BYTES / 16, sink); CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&ms, a, b));
        std::printf("zero-copy seq read grid %4d: %.1f GB/s\n", grid, BYTES / (ms * 1e6));
    }
    std::mt19937 rng(1);
    for (int nb : {16, 64, 256, 1024, 5120}) {   // 5120 块 = 2048 cell × 10 层 / 4 × 8 KiB 的量级
        std::vector<int> idx(nb); for (auto& x : idx) x = rng() % (BYTES / 8192);
        int* di; CK(cudaMalloc(&di, nb * 4)); CK(cudaMemcpy(di, idx.data(), nb * 4, cudaMemcpyHostToDevice));
        k_read_blocks<<<nb, 256>>>((const uint4*) hd, di, (uint4*) d); CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(a)); for (int r = 0; r < 10; ++r) k_read_blocks<<<nb, 256>>>((const uint4*) hd, di, (uint4*) d); CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&ms, a, b));
        std::printf("zero-copy random 8KiB blocks x%5d: %.1f us each, %.1f GB/s\n", nb, ms * 100.f, 10.0 * nb * 8192 / (ms * 1e6));
        cudaFree(di);
    }
    return 0;
}
