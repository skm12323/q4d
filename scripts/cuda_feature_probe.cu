// 新环境的 CUDA 特性与带宽探针：PDL 启动属性、线程块 cluster + DSMEM、条件图节点（WHILE）、cp.async、显存带宽、可分配显存上限。
// 编译：nvcc -O2 -arch=sm_120a -o /tmp/probe cuda_feature_probe.cu && /tmp/probe
#include <cooperative_groups.h>
#include <cstdio>
#include <vector>
namespace cg = cooperative_groups;
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::printf("  FAIL %s: %s\n", #x, cudaGetErrorString(e)); return false; } } while (0)

__global__ void k_pdl(int* p) { asm volatile("griddepcontrol.wait;"); atomicAdd(p, 1); asm volatile("griddepcontrol.launch_dependents;"); }
__global__ void __cluster_dims__(4, 1, 1) k_cluster(int* out) {
    __shared__ int v;
    cg::cluster_group c = cg::this_cluster();
    if (threadIdx.x == 0) v = (int) c.block_rank() + 1;
    c.sync();
    if (threadIdx.x == 0) out[blockIdx.x] = *c.map_shared_rank(&v, (c.block_rank() + 1) % 4);
    c.sync();
}
__global__ void k_body(int* n, cudaGraphConditionalHandle h) {
    if (++*n >= 10) cudaGraphSetConditional(h, 0);
}
__global__ void k_cpasync(const float4* src, float* out) {
    __shared__ __align__(16) float4 buf[256];
    unsigned d = (unsigned) __cvta_generic_to_shared(buf + threadIdx.x);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src + threadIdx.x) : "memory");
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    out[threadIdx.x] = buf[threadIdx.x].x;
}
__global__ void k_read(const float4* p, size_t n, float* sink) {
    float s = 0.f;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) { float4 v = __ldcs(p + i); s += v.x + v.y + v.z + v.w; }
    if (s == 1234.5f) *sink = s;
}

static bool t_pdl() {
    int* d; CK(cudaMalloc(&d, 4)); CK(cudaMemset(d, 0, 4));
    cudaLaunchConfig_t cfg = {}; cfg.gridDim = 1; cfg.blockDim = 32;
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    for (int i = 0; i < 4; ++i) CK(cudaLaunchKernelEx(&cfg, k_pdl, d));
    int h; CK(cudaMemcpy(&h, d, 4, cudaMemcpyDeviceToHost));
    std::printf("  PDL: %s (%d)\n", h == 128 ? "OK" : "WRONG", h); return h == 128;
}
static bool t_cluster() {
    int* d; CK(cudaMalloc(&d, 8 * 4));
    k_cluster<<<8, 64>>>(d); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    int h[8]; CK(cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost));
    bool ok = true; for (int b = 0; b < 8; ++b) ok &= h[b] == (b % 4 + 1) % 4 + 1;
    std::printf("  cluster + DSMEM: %s\n", ok ? "OK" : "WRONG"); return ok;
}
static bool t_cond() {
    int* n; CK(cudaMalloc(&n, 4)); CK(cudaMemset(n, 0, 4));
    cudaGraph_t g; CK(cudaGraphCreate(&g, 0));
    cudaGraphConditionalHandle h; CK(cudaGraphConditionalHandleCreate(&h, g, 1, cudaGraphCondAssignDefault));
    cudaGraphNodeParams p{}; p.type = cudaGraphNodeTypeConditional; p.conditional.handle = h; p.conditional.type = cudaGraphCondTypeWhile; p.conditional.size = 1;
    cudaGraphNode_t node; CK(cudaGraphAddNode(&node, g, nullptr, 0, &p));
    cudaStream_t s; CK(cudaStreamCreate(&s));
    CK(cudaStreamBeginCaptureToGraph(s, p.conditional.phGraph_out[0], nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    k_body<<<1, 1, 0, s>>>(n, h);
    cudaGraph_t tmp; CK(cudaStreamEndCapture(s, &tmp));
    cudaGraphExec_t ex; CK(cudaGraphInstantiate(&ex, g, 0)); CK(cudaGraphLaunch(ex, s)); CK(cudaStreamSynchronize(s));
    int hn; CK(cudaMemcpy(&hn, n, 4, cudaMemcpyDeviceToHost));
    std::printf("  conditional WHILE graph (captured body): %s (%d iterations)\n", hn == 10 ? "OK" : "WRONG", hn); return hn == 10;
}
static bool t_cpasync() {
    float4* s; float* o; CK(cudaMalloc(&s, 256 * 16)); CK(cudaMalloc(&o, 256 * 4));
    std::vector<float4> h(256); for (int i = 0; i < 256; ++i) h[i] = make_float4((float) i, 0, 0, 0);
    CK(cudaMemcpy(s, h.data(), 256 * 16, cudaMemcpyHostToDevice));
    k_cpasync<<<1, 256>>>(s, o); CK(cudaDeviceSynchronize());
    std::vector<float> r(256); CK(cudaMemcpy(r.data(), o, 256 * 4, cudaMemcpyDeviceToHost));
    bool ok = true; for (int i = 0; i < 256; ++i) ok &= r[i] == (float) i;
    std::printf("  cp.async: %s\n", ok ? "OK" : "WRONG"); return ok;
}
static void t_bw() {
    size_t freeb, totb; cudaMemGetInfo(&freeb, &totb);
    std::printf("  cudaMemGetInfo: free %.2f GiB / total %.2f GiB\n", freeb / 1073741824.0, totb / 1073741824.0);
    // 可分配上限：逐 512 MiB 申请
    std::vector<void*> blocks; size_t got = 0;
    for (;;) { void* p; if (cudaMalloc(&p, 512ull << 20) != cudaSuccess) { cudaGetLastError(); break; } blocks.push_back(p); got += 512ull << 20; if (got > (40ull << 30)) break; }
    std::printf("  max allocatable (512 MiB steps): %.1f GiB\n", got / 1073741824.0);
    for (void* p : blocks) cudaFree(p);
    const size_t bytes = 4ull << 30; float4* p; float* sink;
    if (cudaMalloc(&p, bytes) != cudaSuccess) { cudaGetLastError(); std::printf("  bandwidth: cannot allocate 4 GiB\n"); return; }
    cudaMalloc(&sink, 4); cudaMemset(p, 0, bytes);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int w = 0; w < 3; ++w) k_read<<<170 * 8, 512>>>(p, bytes / 16, sink);
    cudaEventRecord(a); for (int i = 0; i < 20; ++i) k_read<<<170 * 8, 512>>>(p, bytes / 16, sink); cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    std::printf("  DRAM read bandwidth: %.0f GB/s\n", 20.0 * bytes / (ms * 1e6));
    // 小 kernel 的发射 + 完成延迟（graph 内 1000 个空 kernel）
    cudaStream_t s; cudaStreamCreate(&s); cudaGraph_t g; cudaGraphExec_t ex;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
    for (int i = 0; i < 1000; ++i) k_read<<<1, 32, 0, s>>>(p, 0, sink);
    cudaStreamEndCapture(s, &g); cudaGraphInstantiate(&ex, g, 0);
    cudaGraphLaunch(ex, s); cudaStreamSynchronize(s);
    cudaEventRecord(a, s); cudaGraphLaunch(ex, s); cudaEventRecord(b, s); cudaEventSynchronize(b);
    cudaEventElapsedTime(&ms, a, b);
    std::printf("  graph of 1000 empty kernels: %.2f us per kernel\n", ms * 1000.0 / 1000);
    int sms, clk; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0); cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0);
    std::printf("  SMs: %d, clock attr: %d MHz\n", sms, clk / 1000);
}
int main() {
    cudaDeviceProp pr; cudaGetDeviceProperties(&pr, 0);
    std::printf("device: %s, cc %d.%d, %.1f GiB\n", pr.name, pr.major, pr.minor, pr.totalGlobalMem / 1073741824.0);
    t_pdl(); t_cluster(); t_cond(); t_cpasync(); t_bw();
    return 0;
}
