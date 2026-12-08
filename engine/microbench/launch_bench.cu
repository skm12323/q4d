// kernel 边界的纯开销：CUDA graph 里串 N 个几乎不做事的 kernel（每个读上游写的一个值、写一个值，形成真实的数据依赖），
// 用 q4d_launch（与引擎相同的 PDL 写法）发射。比较不同网格大小、开 / 关 PDL 时每个 kernel 的平均耗时。
// 另测"每块读 B 字节"的版本，看在有少量真实读取时边界开销是否被掩盖。
// 用法：launch_bench [N=600]；Q4D_NO_PDL=1 关 PDL
#include "q4d/launch.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace q4d;

__global__ void k_chain(const float* in, float* out, const float* big, int bytes_per_block) {
    pdl_sync();
    float v = in[threadIdx.x & 31];
    if (bytes_per_block) {   // 每块读 bytes_per_block 字节（每块不同区域），模拟少量真实读取
        const float4* p = (const float4*) (big + (size_t) blockIdx.x * (bytes_per_block / 4));
        float acc = 0.f;
        for (int i = threadIdx.x; i < bytes_per_block / 16; i += blockDim.x) { const float4 q = p[i]; acc += q.x + q.y + q.z + q.w; }
        v += acc * 1e-30f;
    }
    if (blockIdx.x == 0 && threadIdx.x < 32) out[threadIdx.x] = v + 1.f;
}

int main(int argc, char** argv) {
    const int N = argc > 1 ? std::atoi(argv[1]) : 600;
    float *a, *b, *big;
    Q4D_CK(cudaMalloc(&a, 128)); Q4D_CK(cudaMalloc(&b, 128)); Q4D_CK(cudaMemset(a, 0, 128)); Q4D_CK(cudaMemset(b, 0, 128));
    const size_t BIG = 512u << 20; Q4D_CK(cudaMalloc(&big, BIG)); Q4D_CK(cudaMemset(big, 0, BIG));
    cudaStream_t st; Q4D_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaEvent_t e0, e1; Q4D_CK(cudaEventCreate(&e0)); Q4D_CK(cudaEventCreate(&e1));
    std::printf("%d kernels/graph, PDL %s\n", N, pdl_enabled() ? "on" : "off");
    std::printf("%6s %8s %8s %12s\n", "grid", "threads", "KB/blk", "us/kernel");
    const int grids[] = {1, 64, 170, 340, 680};
    const int kbs[] = {0, 16, 64};
    for (int kb : kbs) for (int g : grids) for (int th : {256, 1024}) {
        if (th == 1024 && g > 170) continue;
        if ((size_t) g * kb * 1024 * 2 > BIG) continue;
        cudaGraph_t gr; cudaGraphExec_t ge;
        Q4D_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < N; ++i) {
            // 每个 kernel 读不同区域，避免 L2 命中（两份缓冲交替作依赖）
            const size_t span = (size_t) g * kb * 256, slots = span ? (BIG / 4) / span : 1;   // 以 float 计；区域按 span 对齐
            const float* bp = big + (span ? (size_t) (i % slots) * span : 0);
            q4d_launch(k_chain, g, th, 0, st, (i & 1) ? b : a, (i & 1) ? a : b, bp, kb * 1024);
        }
        Q4D_CK(cudaStreamEndCapture(st, &gr)); Q4D_CK(cudaGraphInstantiate(&ge, gr, 0));
        for (int w = 0; w < 3; ++w) Q4D_CK(cudaGraphLaunch(ge, st));
        std::vector<float> ts;
        for (int r = 0; r < 10; ++r) {
            Q4D_CK(cudaEventRecord(e0, st)); Q4D_CK(cudaGraphLaunch(ge, st)); Q4D_CK(cudaEventRecord(e1, st));
            Q4D_CK(cudaEventSynchronize(e1)); float ms; Q4D_CK(cudaEventElapsedTime(&ms, e0, e1)); ts.push_back(ms);
        }
        std::sort(ts.begin(), ts.end());
        std::printf("%6d %8d %8d %12.3f\n", g, th, kb, ts[5] * 1e3f / N);
        Q4D_CK(cudaGraphExecDestroy(ge)); Q4D_CK(cudaGraphDestroy(gr));
    }
    return 0;
}
