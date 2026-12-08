// 门控路由微基准：40 层各一份独立的 F32 门控矩阵（256×2048），每次重放前清空 L2（模拟解码时权重是冷的）。
// 计时 = 一次 graph 重放（40 次调用）的中位数 / 40。
// 用法：router_bench [重放次数]；Q4D_GATE_DBG=1 跳过尾部（top-8 与并集），=2 连计数器一起跳过，用于拆分耗时。
// 打印：T=1 旧路径（gemv + router_top8）、gate_router 在 T=1..4 的每层 µs，以及与旧路径的 top-8 结果是否一致。
#include "q4d/kernels.cuh"
#include "q4d/gemv.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace q4d;

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 30;
    constexpr int L = N_LAYER, VMAX = 6, UMAX = 64;
    const size_t mat = (size_t) N_EXPERT * N_EMBD * sizeof(float);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 0.02f);
    std::vector<float> hw((size_t) N_EXPERT * N_EMBD);
    uint8_t* dw; Q4D_CK(cudaMalloc(&dw, mat * L));
    std::vector<WView> W(L);
    for (int l = 0; l < L; ++l) {
        for (auto& v : hw) v = nd(rng);
        Q4D_CK(cudaMemcpy(dw + mat * l, hw.data(), mat, cudaMemcpyHostToDevice));
        W[l] = {dw + mat * l, WType::F32, N_EMBD, N_EXPERT, 1, (size_t) N_EMBD * sizeof(float), mat};
    }
    std::vector<float> hx((size_t) VMAX * N_EMBD);
    for (auto& v : hx) v = nd(rng) * 50.f;
    float *x, *lg, *rw, *uw; int32_t *ids, *uids, *umap;
    Q4D_CK(cudaMalloc(&x, hx.size() * 4)); Q4D_CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    Q4D_CK(cudaMalloc(&lg, (size_t) L * VMAX * N_EXPERT * 4)); Q4D_CK(cudaMalloc(&rw, (size_t) L * VMAX * 8 * 4));
    Q4D_CK(cudaMalloc(&ids, (size_t) L * VMAX * 8 * 4)); Q4D_CK(cudaMalloc(&uids, (size_t) L * UMAX * 4));
    Q4D_CK(cudaMalloc(&umap, (size_t) L * VMAX * 8 * 4)); Q4D_CK(cudaMalloc(&uw, (size_t) L * UMAX * VMAX * 4));
    void* flush; const size_t FL = 256u << 20; Q4D_CK(cudaMalloc(&flush, FL));
    cudaStream_t st; Q4D_CK(cudaStreamCreate(&st));
    cudaEvent_t e0, e1; Q4D_CK(cudaEventCreate(&e0)); Q4D_CK(cudaEventCreate(&e1));

    auto run = [&](const char* name, auto&& body) {
        cudaGraph_t g; cudaGraphExec_t ge;
        Q4D_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < L; ++l) body(l);
        Q4D_CK(cudaStreamEndCapture(st, &g)); Q4D_CK(cudaGraphInstantiate(&ge, g, 0));
        std::vector<float> ts;
        for (int r = 0; r < 10; ++r) Q4D_CK(cudaGraphLaunch(ge, st));   // 预热（时钟升频）
        for (int r = 0; r < reps; ++r) {
            Q4D_CK(cudaMemsetAsync(flush, r & 0xff, FL, st));
            Q4D_CK(cudaEventRecord(e0, st)); Q4D_CK(cudaGraphLaunch(ge, st)); Q4D_CK(cudaEventRecord(e1, st));
            Q4D_CK(cudaEventSynchronize(e1)); float ms; Q4D_CK(cudaEventElapsedTime(&ms, e0, e1)); ts.push_back(ms);
        }
        std::sort(ts.begin(), ts.end());
        std::printf("%-28s %7.2f us/layer\n", name, ts[ts.size() / 2] * 1e3f / L);
        Q4D_CK(cudaGraphExecDestroy(ge)); Q4D_CK(cudaGraphDestroy(g));
    };
    gate_router(W[0], x, N_EMBD, lg, ids, rw, 1, VMAX, UMAX, uids, umap, uw, st);   // 预热（未捕获）：让 Q4D_GATE_DBG 在捕获前写入
    Q4D_CK(cudaStreamSynchronize(st));
    // T=1 旧路径：gemv（F32）+ router_top8
    run("T=1 gemv + router_top8", [&](int l) {
        GemvArgs a; a.w = W[l]; a.x = x; a.y = lg + (size_t) l * VMAX * N_EXPERT;
        gemv(a, st); router_top8(a.y, ids + l * VMAX * 8, rw + l * VMAX * 8, st, 1);
    });
    std::vector<int32_t> ref(8 * L); Q4D_CK(cudaStreamSynchronize(st));
    for (int l = 0; l < L; ++l) Q4D_CK(cudaMemcpy(ref.data() + 8 * l, ids + l * VMAX * 8, 32, cudaMemcpyDeviceToHost));
    for (int T = 1; T <= 4; ++T) {
        char nm[64]; std::snprintf(nm, sizeof nm, "gate_router T=%d", T);
        run(nm, [&](int l) {
            gate_router(W[l], x, N_EMBD, lg + (size_t) l * VMAX * N_EXPERT, ids + l * VMAX * 8, rw + l * VMAX * 8, T, VMAX, UMAX,
                        uids + l * UMAX, umap + l * VMAX * 8, uw + (size_t) l * UMAX * VMAX, st);
        });
        if (T == 1) {
            std::vector<int32_t> got(8 * L); Q4D_CK(cudaStreamSynchronize(st));
            for (int l = 0; l < L; ++l) Q4D_CK(cudaMemcpy(got.data() + 8 * l, ids + l * VMAX * 8, 32, cudaMemcpyDeviceToHost));
            std::printf("  top-8 ids vs old path: %s\n", got == ref ? "identical" : "DIFFERENT");
        }
    }
    if (argc > 2) {   // 输出逐字节转储：<前缀>_T<t>.bin（logits、ids、rw、uids、umap、uw），用来比较新旧两版
        for (int T = 1; T <= 4; ++T) {
            Q4D_CK(cudaMemset(lg, 0, (size_t) L * VMAX * N_EXPERT * 4)); Q4D_CK(cudaMemset(uids, 0, (size_t) L * UMAX * 4));
            Q4D_CK(cudaMemset(umap, 0, (size_t) L * VMAX * 8 * 4)); Q4D_CK(cudaMemset(uw, 0, (size_t) L * UMAX * VMAX * 4));
            for (int l = 0; l < L; ++l)
                gate_router(W[l], x, N_EMBD, lg + (size_t) l * VMAX * N_EXPERT, ids + l * VMAX * 8, rw + l * VMAX * 8, T, VMAX, UMAX,
                            uids + l * UMAX, umap + l * VMAX * 8, uw + (size_t) l * UMAX * VMAX, st);
            Q4D_CK(cudaStreamSynchronize(st));
            auto dump = [&](FILE* f, const void* d, size_t n) { std::vector<char> h(n); Q4D_CK(cudaMemcpy(h.data(), d, n, cudaMemcpyDeviceToHost)); std::fwrite(h.data(), 1, n, f); };
            char fn[512]; std::snprintf(fn, sizeof fn, "%s_T%d.bin", argv[2], T);
            FILE* f = std::fopen(fn, "wb");
            for (int l = 0; l < L; ++l) {
                dump(f, lg + (size_t) l * VMAX * N_EXPERT, (size_t) T * N_EXPERT * 4);
                dump(f, ids + l * VMAX * 8, (size_t) T * 32); dump(f, rw + l * VMAX * 8, (size_t) T * 32);
                if (T > 1) { dump(f, uids + l * UMAX, UMAX * 4); dump(f, umap + l * VMAX * 8, (size_t) T * 32); dump(f, uw + (size_t) l * UMAX * VMAX, (size_t) UMAX * VMAX * 4); }
            }
            std::fclose(f);
        }
        std::printf("dumped %s_T1..4.bin\n", argv[2]);
    }
    return 0;
}
