// Use distinct Q8_0 matrices for all 81 launches, matching the decode weight working set.
#include "q4d/kernels.cuh"
#include <array>
#include <cstring>
#include <random>
#include <vector>

using namespace q4d;

namespace {
constexpr int MIXES = 2 * N_LAYER + 1;
constexpr int MAX_T = VMAX_DEEP, REPLAYS = 50;
constexpr int Q8_BLOCK_BYTES = 34;
constexpr size_t ROW_BYTES = HC_LR / 32 * Q8_BLOCK_BYTES;
constexpr size_t MAT_BYTES = HC * N_EMBD * ROW_BYTES;
constexpr size_t WEIGHT_BYTES = MIXES * MAT_BYTES;
constexpr size_t P_STRIDE = HC * 512, SS_PER_MIX = HC * 8, SS_STRIDE = MIXES * SS_PER_MIX;
constexpr size_t XW_STRIDE = HC * N_EMBD, MIXED_STRIDE = N_EMBD, V_STRIDE = 512, QM_STRIDE = N_EMBD / 32;

std::array<WView, MIXES> make_weights(uint8_t* device, std::mt19937& rng) {
    std::array<WView, MIXES> weights;
    std::vector<uint8_t> host(MAT_BYTES);
    for (auto& w : weights) {
        for (size_t b = 0; b < MAT_BYTES; b += Q8_BLOCK_BYTES) {
            const uint16_t scale = 0x1800 + (rng() & 0x07ff);
            host[b] = static_cast<uint8_t>(scale);
            host[b + 1] = static_cast<uint8_t>(scale >> 8);
            for (int q = 0; q < 32; q += 4) {
                const uint32_t packed = rng();
                std::memcpy(host.data() + b + 2 + q, &packed, sizeof packed);
            }
        }
        Q4D_CK(cudaMemcpy(device, host.data(), MAT_BYTES, cudaMemcpyHostToDevice));
        w = {device, WType::Q8_0, HC_LR, HC * N_EMBD, 1, ROW_BYTES, MAT_BYTES};
        device += MAT_BYTES;
    }
    return weights;
}

float* make_input(size_t count, float min, float max, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(min, max);
    std::vector<float> host(count);
    for (float& x : host) x = dist(rng);
    float* device;
    Q4D_CK(cudaMalloc(&device, host.size() * sizeof(float)));
    Q4D_CK(cudaMemcpy(device, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
    return device;
}

struct Output {
    float* mixed;
    float* v;
    Q8_1Block* qm;
};

using UpMix = decltype(&hc_up_mix);

cudaGraphExec_t capture(cudaStream_t st, UpMix up_mix, const std::array<WView, MIXES>& weights,
                        const float* P, const float* ss, const float* xw, Output out, int T) {
    HcRows ro;
    ro.n = T; ro.P = P_STRIDE; ro.ss = SS_STRIDE; ro.xw = XW_STRIDE;
    ro.mixed = MIXED_STRIDE; ro.v = V_STRIDE; ro.qm = QM_STRIDE;
    cudaGraph_t graph;
    Q4D_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < MIXES; ++i) {
        const size_t base = i * T;
        const int rows = i == MIXES - 1 ? HC_LR : HC_LR + HC;
        up_mix(weights[i], P + base * ro.P, rows, ss + i * SS_PER_MIX, xw + base * ro.xw,
               out.mixed + base * ro.mixed, out.v + base * ro.v, st, out.qm + base * ro.qm, ro);
    }
    Q4D_CK(cudaStreamEndCapture(st, &graph));
    cudaGraphExec_t exec;
    Q4D_CK(cudaGraphInstantiate(&exec, graph, 0));
    Q4D_CK(cudaGraphDestroy(graph));
    return exec;
}

template <class T>
bool compare(const char* name, const T* old_device, const T* new_device, int rows, size_t stride) {
    const size_t count = MIXES * rows * stride, bytes = count * sizeof(T);
    std::vector<T> old_out(count), new_out(count);
    Q4D_CK(cudaMemcpy(old_out.data(), old_device, bytes, cudaMemcpyDeviceToHost));
    Q4D_CK(cudaMemcpy(new_out.data(), new_device, bytes, cudaMemcpyDeviceToHost));
    if (std::memcmp(old_out.data(), new_out.data(), bytes) == 0) return true;
    size_t i = 0;
    while (std::memcmp(&old_out[i], &new_out[i], sizeof(T)) == 0) ++i;
    std::fprintf(stderr, "T=%d: launch=%zu token_row=%zu %s[%zu] differs\n",
                 rows, i / (rows * stride), i / stride % rows, name, i % stride);
    return false;
}
}  // namespace

int main() {
    const char* old = std::getenv("Q4D_UPMIX_OLD");
    if (old && std::strcmp(old, "1") == 0) {
        std::fprintf(stderr, "Unset Q4D_UPMIX_OLD to benchmark both paths.\n");
        return 1;
    }
    std::mt19937 rng(1);
    float* P = make_input(MIXES * MAX_T * P_STRIDE, -2.f, 2.f, rng);
    float* ss = make_input(MAX_T * SS_STRIDE, 128.f, 384.f, rng);
    float* xw = make_input(MIXES * MAX_T * XW_STRIDE, -2.f, 2.f, rng);
    uint8_t* dw;
    Q4D_CK(cudaMalloc(&dw, WEIGHT_BYTES));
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
    const char* mode = std::getenv("Q4D_UPMIX_MODE");
    std::printf("%d launches/graph, %zu MiB weights, %d timed replays, PDL %s, mode %s\n",
                MIXES, WEIGHT_BYTES >> 20, REPLAYS, std::getenv("Q4D_NO_PDL") ? "off" : "on", mode ? mode : "auto");
    std::printf(" T   old us/launch   new us/launch   mixed    v      qm\n");

    constexpr int OLD = 0, NEW = 1;
    const UpMix paths[] = {hc_up_mix_legacy, hc_up_mix};
    bool all_match = true;
    for (int T = 1; T <= MAX_T; ++T) {
        const size_t slots = MIXES * T;
        Output out[2];
        cudaGraphExec_t graphs[2];
        for (int side : {OLD, NEW}) {
            auto& dst = out[side];
            const size_t mixed_bytes = slots * MIXED_STRIDE * sizeof(float);
            const size_t v_bytes = slots * V_STRIDE * sizeof(float);
            const size_t qm_bytes = slots * QM_STRIDE * sizeof(Q8_1Block);
            Q4D_CK(cudaMalloc(&dst.mixed, mixed_bytes));
            Q4D_CK(cudaMalloc(&dst.v, v_bytes));
            Q4D_CK(cudaMalloc(&dst.qm, qm_bytes));
            Q4D_CK(cudaMemsetAsync(dst.mixed, 0xa5, mixed_bytes, st));
            Q4D_CK(cudaMemsetAsync(dst.v, 0xa5, v_bytes, st));
            Q4D_CK(cudaMemsetAsync(dst.qm, 0xa5, qm_bytes, st));
            Q4D_CK(cudaStreamSynchronize(st));
            graphs[side] = capture(st, paths[side], weights, P, ss, xw, dst, T);
        }
        for (int i = 0; i < 3; ++i) {
            for (auto graph : graphs) Q4D_CK(cudaGraphLaunch(graph, st));
        }
        Q4D_CK(cudaStreamSynchronize(st));

        double total_us[2] = {};
        for (int i = 0; i < REPLAYS; ++i) {
            const int first = i % 2;
            total_us[first] += timed(graphs[first]);
            total_us[1 - first] += timed(graphs[1 - first]);
        }
        const bool mix_match = compare("mixed", out[OLD].mixed, out[NEW].mixed, T, MIXED_STRIDE);
        const bool v_match = compare("v", out[OLD].v, out[NEW].v, T, V_STRIDE);
        const bool qm_match = compare("qm", out[OLD].qm, out[NEW].qm, T, QM_STRIDE);
        std::printf("%2d %15.3f %15.3f   %5s   %4s   %4s\n", T, total_us[OLD] / (REPLAYS * MIXES),
                    total_us[NEW] / (REPLAYS * MIXES), mix_match ? "PASS" : "FAIL",
                    v_match ? "PASS" : "FAIL", qm_match ? "PASS" : "FAIL");
        all_match &= mix_match && v_match && qm_match;

        for (int side : {OLD, NEW}) {
            Q4D_CK(cudaGraphExecDestroy(graphs[side]));
            Q4D_CK(cudaFree(out[side].mixed));
            Q4D_CK(cudaFree(out[side].v));
            Q4D_CK(cudaFree(out[side].qm));
        }
    }
    Q4D_CK(cudaEventDestroy(end));
    Q4D_CK(cudaEventDestroy(start));
    Q4D_CK(cudaStreamDestroy(st));
    Q4D_CK(cudaFree(dw));
    Q4D_CK(cudaFree(xw));
    Q4D_CK(cudaFree(ss));
    Q4D_CK(cudaFree(P));
    return all_match ? 0 : 1;
}
