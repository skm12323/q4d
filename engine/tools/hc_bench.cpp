// Real-weight HC kernel benchmark. No llama context or prefill is needed.
#include "q4d/kernels.cuh"
#include "q4d/model.hpp"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace q4d;
constexpr int Mixes = 2 * N_LAYER + 1, MaxRows = 4;
constexpr int X = HC * N_EMBD, P = HC * 512, V = 512, SS = Mixes * HC * 8, Q = N_EMBD / 32;
enum class Run { Split, Up, Pair, RowReference, Fused };

template <class T> struct Buffer {
    T* data = nullptr;
    size_t size;
    explicit Buffer(size_t n) : size(n) { Q4D_CK(cudaMalloc(&data, size * sizeof(T))); }
    ~Buffer() { Q4D_CK(cudaFree(data)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void clear(cudaStream_t st) { Q4D_CK(cudaMemsetAsync(data, 0xa5, size * sizeof(T), st)); }
};

struct Outputs {
    Buffer<float> p, v, mixed;
    Buffer<Q8_1Block> qm;
    explicit Outputs(int slots) : p(slots * MaxRows * P), v(slots * MaxRows * V),
        mixed(slots * MaxRows * N_EMBD), qm(slots * MaxRows * Q) {}
    void clear(cudaStream_t st) { p.clear(st); v.clear(st); mixed.clear(st); qm.clear(st); }
};

struct Mix { WView down, up; };

struct Bench {
    cudaStream_t st;
    std::array<Mix, Mixes> mix;
    Buffer<float> xw{MaxRows * X}, ss{MaxRows * SS};
    Buffer<HcFuseScratch> scratch{1};

    Bench(const ModelW& w, bool hot) {
        Q4D_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        Q4D_CK(cudaMemsetAsync(scratch.data, 0, sizeof(HcFuseScratch), st));
        for (int l = 0; l < N_LAYER; ++l) {
            mix[2 * l] = {w.L[l].hc_attn.down_inject, w.L[l].hc_attn.up};
            mix[2 * l + 1] = {w.L[l].hc_ffn.down_inject, w.L[l].hc_ffn.up};
        }
        mix.back() = {w.hc_head.down, w.hc_head.up};
        // Repeat one layer's weights for the hot-L2 timing, with the real head still tested separately.
        if (hot) std::fill(mix.begin() + 1, mix.end() - 1, mix.front());

        std::mt19937 rng(147);
        std::vector<float> hx(MaxRows * X), hs(MaxRows * SS);
        for (float& x : hx) x = (static_cast<int>(rng() % 2001) - 1000) / 1000.f;
        for (int r = 0; r < MaxRows; ++r) {
            for (int p = 0; p < HC * 8; ++p) {
                float sum = 0.f;
                for (int i = 0; i < 256; ++i) {
                    const float x = hx[r * X + p * 256 + i];
                    sum += x * x;
                }
                for (int j = 0; j < Mixes; ++j) hs[r * SS + j * HC * 8 + p] = sum;
            }
        }
        Q4D_CK(cudaMemcpy(xw.data, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
        Q4D_CK(cudaMemcpy(ss.data, hs.data(), hs.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    ~Bench() { Q4D_CK(cudaStreamDestroy(st)); }

    cudaGraphExec_t capture(Run run, int rows, Outputs& out, bool keep, const Outputs* saved_p = nullptr) {
        Q4D_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int j = 0; j < Mixes; ++j) {
            const auto& [down, up] = mix[j];
            const int slot = keep ? j * MaxRows : 0;
            float* p = out.p.data + slot * P;
            float* v = out.v.data + slot * V;
            float* m = out.mixed.data + slot * N_EMBD;
            Q8_1Block* qm = out.qm.data + slot * Q;
            const float* sums = ss.data + j * HC * 8;
            GemvArgs a{}; a.w = down; a.x = xw.data;
            if (run == Run::Fused) {
                if (!hc_mix_fused(down, up, sums, a.x, m, v, qm, scratch.data, st)) {
                    std::fprintf(stderr, "HC mix %d has unsupported fused weight layout\n", j);
                    std::abort();
                }
            } else if (run == Run::RowReference) {
                for (int r = 0; r < rows; ++r) {
                    a.x = xw.data + r * X;
                    gemv_hc_split(a, p + r * P, st);
                    hc_up_mix(up, p + r * P, down.out, sums + r * SS, a.x, m + r * N_EMBD, v + r * V, st, qm + r * Q);
                }
            } else {
                HcRows ro; ro.n = rows; ro.P = P; ro.ss = SS; ro.xw = X; ro.mixed = N_EMBD; ro.v = V; ro.qm = Q;
                if (run != Run::Up) gemv_hc_split(a, p, st, rows, X, P);
                if (run != Run::Split) {
                    const float* in = saved_p ? saved_p->p.data + j * MaxRows * P : p;
                    hc_up_mix(up, in, down.out, sums, a.x, m, v, st, qm, ro);
                }
            }
        }
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        Q4D_CK(cudaStreamEndCapture(st, &graph));
        Q4D_CK(cudaGraphInstantiate(&exec, graph, 0));
        Q4D_CK(cudaGraphDestroy(graph));
        return exec;
    }

    double time(Run run, int rows, Outputs& out, int repeats, const Outputs* saved_p = nullptr) {
        auto graph = capture(run, rows, out, false, saved_p);
        for (int i = 0; i < 8; ++i) Q4D_CK(cudaGraphLaunch(graph, st));
        Q4D_CK(cudaStreamSynchronize(st));
        cudaEvent_t start, end;
        Q4D_CK(cudaEventCreate(&start));
        Q4D_CK(cudaEventCreate(&end));
        Q4D_CK(cudaEventRecord(start, st));
        for (int i = 0; i < repeats; ++i) Q4D_CK(cudaGraphLaunch(graph, st));
        Q4D_CK(cudaEventRecord(end, st));
        Q4D_CK(cudaEventSynchronize(end));
        float ms;
        Q4D_CK(cudaEventElapsedTime(&ms, start, end));
        Q4D_CK(cudaEventDestroy(start));
        Q4D_CK(cudaEventDestroy(end));
        Q4D_CK(cudaGraphExecDestroy(graph));
        return ms * 1000.0 / repeats;
    }
};

template <class T, class Width> void check(const char* name, const Buffer<T>& ref, const Buffer<T>& got,
                                           int rows, int stride, Width width) {
    std::vector<T> a(ref.size), b(got.size);
    Q4D_CK(cudaMemcpy(a.data(), ref.data, a.size() * sizeof(T), cudaMemcpyDeviceToHost));
    Q4D_CK(cudaMemcpy(b.data(), got.data, b.size() * sizeof(T), cudaMemcpyDeviceToHost));
    for (int j = 0; j < Mixes; ++j) {
        const int count = width(j);
        for (int r = 0; r < rows; ++r) {
            const int offset = (j * MaxRows + r) * stride;
            for (int i = 0; i < count; ++i) {
                if (std::memcmp(a.data() + offset + i, b.data() + offset + i, sizeof(T)) != 0) {
                    std::fprintf(stderr, "bit mismatch %s T=%d mix=%d row=%d element=%d\n", name, rows, j, r, i);
                    std::exit(1);
                }
            }
        }
    }
}

void check_replay(Bench& b, Run run, int rows, Outputs& ref, Outputs& out) {
    auto graph = b.capture(run, rows, out, true);
    for (int replay = 0; replay < 2; ++replay) {
        out.clear(b.st);
        Q4D_CK(cudaGraphLaunch(graph, b.st));
        Q4D_CK(cudaStreamSynchronize(b.st));
        if (run != Run::Fused) check("P", ref.p, out.p, rows, P, [&](int j) { return HC * b.mix[j].down.out; });
        check("v", ref.v, out.v, rows, V, [&](int j) { return b.mix[j].down.out; });
        check("mixed", ref.mixed, out.mixed, rows, N_EMBD, [](int) { return N_EMBD; });
        check("q8_1", ref.qm, out.qm, rows, Q, [](int) { return Q; });
    }
    Q4D_CK(cudaGraphExecDestroy(graph));
    std::printf("%s T=%d: bitwise match (%d mixes, 2 graph replays)\n", run == Run::Fused ? "fused" : "split+up", rows, Mixes);
}

void run_bench(const ModelW& w, bool hot, int repeats) {
    Bench b(w, hot);
    Outputs ref(Mixes), checked(Mixes), timed(1);
    auto graph = b.capture(Run::RowReference, MaxRows, ref, true);
    Q4D_CK(cudaGraphLaunch(graph, b.st));
    Q4D_CK(cudaStreamSynchronize(b.st));
    Q4D_CK(cudaGraphExecDestroy(graph));
    for (int t = 1; t <= MaxRows; ++t) check_replay(b, Run::Pair, t, ref, checked);
    check_replay(b, Run::Fused, 1, ref, checked);
    if (!repeats) return;

    std::printf("Timing %s weights, %s multi-row CTAs, %d graph launches\n",
                hot ? "hot-L2" : "81 distinct", hc_shared_rows_enabled() ? "shared" : "legacy", repeats);
    std::puts(" T     split       up_mix     split+up      fused       pair/T1  (us per 81 mixes)");
    double base = 0;
    for (int t = 1; t <= MaxRows; ++t) {
        const double split = b.time(Run::Split, t, timed, repeats);
        const double up = b.time(Run::Up, t, timed, repeats, &ref);
        const double pair = b.time(Run::Pair, t, timed, repeats);
        if (t == 1) {
            base = pair;
            const double fused = b.time(Run::Fused, 1, timed, repeats);
            std::printf("%2d %10.2f %12.2f %12.2f %10.2f %11.3f\n", t, split, up, pair, fused, pair / base);
            std::printf("T=1 per mix: split+up %.3f us, fused %.3f us\n", pair / Mixes, fused / Mixes);
        } else {
            std::printf("%2d %10.2f %12.2f %12.2f %10s %11.3f\n", t, split, up, pair, "-", pair / base);
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argc > 4 || (argc == 4 && std::strcmp(argv[3], "--hot") != 0)) {
        std::fprintf(stderr, "usage: %s shard1.gguf [repeats=100, 0=check only] [--hot]\n", argv[0]);
        return 1;
    }
    const int repeats = argc > 2 ? std::atoi(argv[2]) : 100;
    if (repeats < 0) return 1;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    static llama_model_tensor_buft_override overrides[] = {{"per_layer_token_embd", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    mp.tensor_buft_overrides = overrides;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    ModelW w;
    load_model_views(model, w);
    run_bench(w, argc == 4, repeats);
    llama_model_free(model);
    llama_backend_free();
}
