// 81 组随机 Q8_0 权重，按解码顺序捕获旧/新 HC split 图，逐位对拍并计时。
#include "q4d/gemv.hpp"
#include <array>
#include <cstring>
#include <random>
#include <vector>

using namespace q4d;

namespace {
constexpr int MIXES = 2 * N_LAYER + 1;
constexpr int MAX_T = VMAX_DEEP;
constexpr int REPLAYS = 50;
constexpr int IN = HC * N_EMBD;
constexpr size_t X_STRIDE = IN, P_STRIDE = HC * 512;
constexpr int Q8_BLOCK_BYTES = 34;
constexpr size_t ROW_BYTES = IN / 32 * Q8_BLOCK_BYTES;
constexpr int OUT_INJECT = HC_LR + HC, OUT_HEAD = HC_LR;
constexpr size_t WEIGHT_BYTES = ((MIXES - 1) * OUT_INJECT + OUT_HEAD) * ROW_BYTES;

std::array<WView, MIXES> make_weights(uint8_t* device, std::mt19937& rng) {
    std::array<WView, MIXES> views;
    std::vector<uint8_t> host(OUT_INJECT * ROW_BYTES);
    for (int i = 0; i < MIXES; ++i) {
        const int out = i == MIXES - 1 ? OUT_HEAD : OUT_INJECT;
        const size_t bytes = out * ROW_BYTES;
        for (size_t b = 0; b < bytes; b += Q8_BLOCK_BYTES) {
            const uint16_t d = 0x2000 + (rng() & 0x0fff);  // 有限的 FP16 缩放，按小端存储
            host[b] = static_cast<uint8_t>(d);
            host[b + 1] = static_cast<uint8_t>(d >> 8);
            for (int q = 0; q < 32; q += 4) {
                const uint32_t packed = rng();
                std::memcpy(host.data() + b + 2 + q, &packed, sizeof packed);
            }
        }
        Q4D_CK(cudaMemcpy(device, host.data(), bytes, cudaMemcpyHostToDevice));
        views[i] = {device, WType::Q8_0, IN, out, 1, ROW_BYTES, bytes};
        device += bytes;
    }
    return views;
}

using Split = decltype(&gemv_hc_split);

cudaGraphExec_t capture(cudaStream_t st, Split split, const std::array<WView, MIXES>& weights,
                        const float* x, float* P, int T) {
    cudaGraph_t graph;
    Q4D_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < MIXES; ++i) {
        GemvArgs a{};
        a.w = weights[i];
        a.x = x;
        split(a, P + i * T * P_STRIDE, st, T, X_STRIDE, P_STRIDE);
    }
    Q4D_CK(cudaStreamEndCapture(st, &graph));
    cudaGraphExec_t exec;
    Q4D_CK(cudaGraphInstantiate(&exec, graph, 0));
    Q4D_CK(cudaGraphDestroy(graph));
    return exec;
}
}  // namespace

int main() {
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> dist(-2.f, 2.f);
    std::vector<float> x(MAX_T * X_STRIDE);
    for (float& v : x) v = dist(rng);
    uint8_t* dw;
    float* dx;
    Q4D_CK(cudaMalloc(&dw, WEIGHT_BYTES));
    Q4D_CK(cudaMalloc(&dx, x.size() * sizeof(float)));
    Q4D_CK(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    // 一张图读遍所有互不重叠的权重，避免反复测同一张 L2 热矩阵。
    const auto weights = make_weights(dw, rng);

    cudaStream_t st;
    cudaEvent_t start, end;
    Q4D_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    Q4D_CK(cudaEventCreate(&start));
    Q4D_CK(cudaEventCreate(&end));
    const auto timed = [&](cudaGraphExec_t graph) {
        Q4D_CK(cudaEventRecord(start, st));
        Q4D_CK(cudaGraphLaunch(graph, st));
        Q4D_CK(cudaEventRecord(end, st));
        Q4D_CK(cudaEventSynchronize(end));
        float ms;
        Q4D_CK(cudaEventElapsedTime(&ms, start, end));
        return 1000.0 * ms;
    };
    std::printf("%d launches/graph, %zu MiB weights, %d timed replays, PDL %s\n",
                MIXES, WEIGHT_BYTES >> 20, REPLAYS, std::getenv("Q4D_NO_PDL") ? "off" : "on");
    std::printf(" T   old us/launch   new us/launch   memcmp\n");

    bool all_match = true;
    constexpr int OLD = 0, NEW = 1;
    for (int T = 1; T <= MAX_T; ++T) {
        const size_t count = MIXES * T * P_STRIDE;
        const size_t bytes = count * sizeof(float);
        const Split splits[] = {gemv_hc_split_legacy, gemv_hc_split};
        float* dP[2];
        cudaGraphExec_t graphs[2];
        for (int v : {OLD, NEW}) {
            Q4D_CK(cudaMalloc(&dP[v], bytes));
            graphs[v] = capture(st, splits[v], weights, dx, dP[v], T);
            Q4D_CK(cudaMemsetAsync(dP[v], 0xa5, bytes, st));
            Q4D_CK(cudaGraphLaunch(graphs[v], st));
            Q4D_CK(cudaStreamSynchronize(st));
        }

        double total_us[2] = {};
        for (int rep = 0; rep < REPLAYS; ++rep) {
            const int first = rep % 2;
            total_us[first] += timed(graphs[first]);
            total_us[1 - first] += timed(graphs[1 - first]);
        }
        std::vector<float> old_P(count), new_P(count);
        Q4D_CK(cudaMemcpy(old_P.data(), dP[OLD], bytes, cudaMemcpyDeviceToHost));
        Q4D_CK(cudaMemcpy(new_P.data(), dP[NEW], bytes, cudaMemcpyDeviceToHost));
        const bool match = std::memcmp(old_P.data(), new_P.data(), bytes) == 0;
        std::printf("%2d %15.3f %15.3f   %s\n", T, total_us[OLD] / (REPLAYS * MIXES),
                    total_us[NEW] / (REPLAYS * MIXES), match ? "PASS" : "FAIL");
        if (!match) {
            size_t i = 0;
            while (std::memcmp(&old_P[i], &new_P[i], sizeof(float)) == 0) ++i;
            std::fprintf(stderr, "T=%d: first mismatch at launch=%zu token_row=%zu P[%zu]\n",
                         T, i / (T * P_STRIDE), i / P_STRIDE % T, i % P_STRIDE);
        }
        all_match &= match;

        for (int v : {OLD, NEW}) {
            Q4D_CK(cudaGraphExecDestroy(graphs[v]));
            Q4D_CK(cudaFree(dP[v]));
        }
    }
    Q4D_CK(cudaEventDestroy(end));
    Q4D_CK(cudaEventDestroy(start));
    Q4D_CK(cudaStreamDestroy(st));
    Q4D_CK(cudaFree(dx));
    Q4D_CK(cudaFree(dw));
    return all_match ? 0 : 1;
}
