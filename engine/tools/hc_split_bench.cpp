// Q4D_NO_PDL=1 hc_split_bench：每次 graph 重放含 81 个连续 HC split。
#include "q4d/gemv.hpp"
#include <array>
#include <cstring>
#include <random>
#include <vector>

using namespace q4d;

namespace {
constexpr int MIXES = 2 * N_LAYER + 1, MAX_T = 4;
constexpr int XS = HC * N_EMBD, PS = HC * 512;  // hc_mix_v 的 float 行距
constexpr size_t ROW_BYTES = XS / 32 * 34;
constexpr size_t MATRIX_BYTES = (HC_LR + HC) * ROW_BYTES;
using Jobs = std::array<GemvArgs, MIXES>;
using Split = decltype(&gemv_hc_split);

Jobs make_jobs(uint8_t* weights, float* x) {
    Jobs jobs{};
    std::mt19937 rng(12345);
    std::vector<uint8_t> bytes(MATRIX_BYTES);
    for (int m = 0; m < MIXES; ++m) {
        const int out = m == MIXES - 1 ? HC_LR : HC_LR + HC;
        const size_t size = out * ROW_BYTES;
        for (size_t b = 0; b < size; b += 34) {
            // 有限 FP16 scale（含非零尾数）和 32 个 int8，正负均覆盖。
            const uint16_t d = 0x2000u | (rng() & 0x8fffu);
            std::memcpy(bytes.data() + b, &d, sizeof(d));
            for (int q = 0; q < 32; q += 4) {
                const uint32_t packed = rng();
                std::memcpy(bytes.data() + b + 2 + q, &packed, sizeof(packed));
            }
        }
        uint8_t* matrix = weights + m * MATRIX_BYTES;
        Q4D_CK(cudaMemcpy(matrix, bytes.data(), size, cudaMemcpyHostToDevice));
        jobs[m].w = {matrix, WType::Q8_0, XS, out, 1, ROW_BYTES, size};
        jobs[m].x = x + m * MAX_T * XS;
    }
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> input(MIXES * MAX_T * XS);
    for (float& v : input) v = dist(rng);
    Q4D_CK(cudaMemcpy(x, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
    return jobs;
}

cudaGraphExec_t capture(Split split, const Jobs& jobs, float* output, int T, cudaStream_t st) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    Q4D_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int m = 0; m < MIXES; ++m)
        split(jobs[m], output + m * T * PS, st, T, XS, PS);
    Q4D_CK(cudaStreamEndCapture(st, &graph));
    Q4D_CK(cudaGraphInstantiate(&exec, graph, 0));
    Q4D_CK(cudaGraphDestroy(graph));
    return exec;
}

double mean_us(cudaGraphExec_t graph, cudaStream_t st, cudaEvent_t start, cudaEvent_t stop) {
    constexpr int REPLAYS = 25;
    Q4D_CK(cudaEventRecord(start, st));
    for (int i = 0; i < REPLAYS; ++i) Q4D_CK(cudaGraphLaunch(graph, st));
    Q4D_CK(cudaEventRecord(stop, st));
    Q4D_CK(cudaEventSynchronize(stop));
    float ms;
    Q4D_CK(cudaEventElapsedTime(&ms, start, stop));
    return ms * 1000.0 / (REPLAYS * MIXES);
}

bool compare(const Jobs& jobs, const float* ref, const float* got, int T) {
    const size_t count = MIXES * T * PS;
    std::vector<uint32_t> lhs(count), rhs(count);
    Q4D_CK(cudaMemcpy(lhs.data(), ref, count * sizeof(float), cudaMemcpyDeviceToHost));
    Q4D_CK(cudaMemcpy(rhs.data(), got, count * sizeof(float), cudaMemcpyDeviceToHost));
    for (int m = 0; m < MIXES; ++m) {
        const int out = jobs[m].w.out;
        for (int t = 0; t < T; ++t) {
            const size_t base = (m * T + t) * PS;
            if (std::memcmp(lhs.data() + base, rhs.data() + base, HC * out * sizeof(float)) != 0) {
                for (int i = 0; i < HC * out; ++i) {
                    if (lhs[base + i] == rhs[base + i]) continue;
                    std::fprintf(stderr, "T=%d mix=%d token=%d route=%d row=%d old=%08x new=%08x\n",
                                 T, m, t, i / out, i % out, lhs[base + i], rhs[base + i]);
                    return false;
                }
            }
            for (int i = HC * out; i < PS; ++i) {
                if (lhs[base + i] == 0xa5a5a5a5u && rhs[base + i] == 0x5a5a5a5au) continue;
                std::fprintf(stderr, "padding overwritten: T=%d mix=%d token=%d offset=%d\n", T, m, t, i);
                return false;
            }
        }
    }
    return true;
}
}  // namespace

int main() {
    if (std::getenv("Q4D_HC_ROWS")) {
        std::fprintf(stderr, "unset Q4D_HC_ROWS to benchmark the default HC split kernel\n");
        return 1;
    }
    cudaStream_t st;
    cudaEvent_t start, stop;
    Q4D_CK(cudaStreamCreate(&st));
    Q4D_CK(cudaEventCreate(&start));
    Q4D_CK(cudaEventCreate(&stop));
    uint8_t* weights;
    float *x, *ref, *got;
    Q4D_CK(cudaMalloc(&weights, MIXES * MATRIX_BYTES));
    Q4D_CK(cudaMalloc(&x, MIXES * MAX_T * XS * sizeof(float)));
    Q4D_CK(cudaMalloc(&ref, MIXES * MAX_T * PS * sizeof(float)));
    Q4D_CK(cudaMalloc(&got, MIXES * MAX_T * PS * sizeof(float)));
    const Jobs jobs = make_jobs(weights, x);
    std::printf("81 distinct Q8_0 matrices, PDL %s, graph mean us/mix\n",
                std::getenv("Q4D_NO_PDL") ? "off" : "on");
    bool ok = true;
    for (int T = 1; T <= MAX_T; ++T) {
        const size_t bytes = MIXES * T * PS * sizeof(float);
        Q4D_CK(cudaMemsetAsync(ref, 0xa5, bytes, st));
        Q4D_CK(cudaMemsetAsync(got, 0x5a, bytes, st));
        Q4D_CK(cudaStreamSynchronize(st));
        const auto old_graph = capture(gemv_hc_split_reference, jobs, ref, T, st);
        const auto new_graph = capture(gemv_hc_split, jobs, got, T, st);
        Q4D_CK(cudaGraphLaunch(old_graph, st));
        Q4D_CK(cudaGraphLaunch(new_graph, st));
        Q4D_CK(cudaStreamSynchronize(st));
        const double old_first = mean_us(old_graph, st, start, stop);
        const double new_first = mean_us(new_graph, st, start, stop);
        const double new_us = (new_first + mean_us(new_graph, st, start, stop)) / 2;
        const double old_us = (old_first + mean_us(old_graph, st, start, stop)) / 2;
        const bool same = compare(jobs, ref, got, T);
        std::printf("T=%d old=%.3f us new=%.3f us memcmp=%s\n", T, old_us, new_us, same ? "PASS" : "FAIL");
        ok &= same;
        Q4D_CK(cudaGraphExecDestroy(old_graph));
        Q4D_CK(cudaGraphExecDestroy(new_graph));
    }
    Q4D_CK(cudaFree(got));
    Q4D_CK(cudaFree(ref));
    Q4D_CK(cudaFree(x));
    Q4D_CK(cudaFree(weights));
    Q4D_CK(cudaEventDestroy(stop));
    Q4D_CK(cudaEventDestroy(start));
    Q4D_CK(cudaStreamDestroy(st));
    return ok ? 0 : 1;
}
