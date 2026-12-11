// Model-free bit checks for deep projections and routing. Run once with
// Q4D_EXPERT_DEEP2=1 and once with =0 to exercise both queue formats.
#include "q4d/kernels.cuh"
#include <algorithm>
#include <cstring>
#include <random>
#include <vector>

using namespace q4d;
namespace {
constexpr int V = VMAX_DEEP, U = V * TOPK;
std::mt19937 rng(42);

template <class T> struct Buffer {
    T* p;
    explicit Buffer(size_t n) { Q4D_CK(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { Q4D_CK(cudaFree(p)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void put(const std::vector<T>& v) {
        Q4D_CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get(size_t n) const {
        std::vector<T> v(n);
        Q4D_CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

void check(bool ok, int t, const char* what) {
    if (!ok) { std::fprintf(stderr, "T=%d failed %s\n", t, what); std::exit(1); }
}

template <class T>
void compare(int t, const char* what, const Buffer<T>& got, const std::vector<T>& ref) {
    const auto out = got.get(ref.size());
    for (size_t i = 0; i < ref.size(); ++i)
        if (std::memcmp(&out[i], &ref[i], sizeof(T))) {
            std::fprintf(stderr, "T=%d %s mismatch at %zu\n", t, what, i);
            std::exit(1);
        }
}

void dense(int in, cudaStream_t st) {
    constexpr int rows = 32, stride = rows + 3, size = 5 * stride * V;
    const WType types[] = {WType::Q8_0, WType::BF16, WType::Q4_K, WType::Q5_K, WType::Q6_K};
    const int bb[] = {34, 2, 144, 176, 210};
    Buffer<uint8_t> w(5 * rows * in * 2);
    Buffer<float> x(V * in), out(size), ref(size);
    Buffer<Q8_1Block> q(V * in / 32);
    Buffer<Gemv2Args> device(5);
    std::vector<float> input(V * in);
    for (float& f : input) f = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
    std::fill_n(input.begin(), 32, 0.f);
    x.put(input);
    std::vector<uint8_t> data(5 * rows * in * 2);
    std::vector<Gemv2Args> jobs(5);
    int blocks = 0;
    for (int i = 0; i < 5; ++i) {
        const int off = i * rows * in * 2;
        const size_t rb = in / (i == 0 ? 32 : i == 1 ? 1 : 256) * bb[i];
        for (size_t b = off; b < off + rows * rb; b += bb[i]) {
            for (int k = 0; k < bb[i]; ++k) data[b + k] = uint8_t(rng());
            // Keep FP16 scales and BF16 weights finite, with random mantissas.
            if (i == 1) data[b + 1] = (rng() & 128) | 0x3e;
            else data[b + (i == 4 ? 209 : 1)] = (rng() & 131) | 0x28;
            if (i == 2 || i == 3) data[b + 3] = (rng() & 3) | 0x28;
        }
        auto& j = jobs[i];
        j.a.w = {w.p + off, types[i], in, rows, 1, rb, rows * rb};
        j.a.x = x.p; j.qx = q.p; j.a.y = ref.p + i * stride * V; j.y_stride = stride;
        j.block0 = blocks;
        blocks += gemv2_blocks(j);
    }
    w.put(data);
    device.put(jobs);
    for (int i = 0; i < 5; ++i) jobs[i].a.y = out.p + i * stride * V;
    gemv2_quantize(x.p, q.p, in, V, st);
    for (int n : {1, 2, 5}) {
        for (int t = 5; t <= V; ++t) {
            Q4D_CK(cudaMemsetAsync(out.p, 0x55, size * sizeof(float), st));
            Q4D_CK(cudaMemsetAsync(ref.p, 0x55, size * sizeof(float), st));
            gemv2_batch(device.p, n, n == 5 ? blocks : jobs[n].block0, t, st);
            check(gemv2_dense_deep(jobs.data(), n, t, st), t, "dense dispatch");
            Q4D_CK(cudaStreamSynchronize(st));
            compare(t, "dense (including padding)", out, ref.get(size));
        }
    }
}

void router(int mode, cudaStream_t st) {
    Buffer<float> x(V * N_EMBD), w(N_EXPERT * N_EMBD), l(V * N_EXPERT), l0(V * N_EXPERT), rw(U), rw0(U), uw(U * V);
    Buffer<int32_t> ids(U), ids0(U), uids(U), umap(U);
    Buffer<DeepExpertTasks> tasks(1);
    std::vector<float> input(V * N_EMBD), weights(N_EXPERT * N_EMBD);
    if (mode == 0) {
        for (float& f : input) f = std::normal_distribution<float>()(rng);
        for (float& f : weights) f = std::normal_distribution<float>(0.f, 0.02f)(rng);
    } else {
        // All equal, disjoint rows with cross-group ties, or seven zero
        // probabilities selected after softmax underflow.
        for (int r = 0; r < V; ++r) {
            input[r * N_EMBD + r] = 1.f;
            if (mode == 2) for (int g = 0; g < 8; ++g) weights[(32 * g + r) * N_EMBD + r] = 1.f;
            if (mode == 3) weights[(255 - r) * N_EMBD + r] = 200.f;
        }
    }
    x.put(input); w.put(weights);
    GemvArgs a{};
    a.w = {(const uint8_t*) w.p, WType::F32, N_EMBD, N_EXPERT, 1, N_EMBD * 4, weights.size() * 4};
    a.x = x.p; a.y = l0.p;
    gemv_rows(a, V, N_EMBD, N_EXPERT, st);
    router_top8(l0.p, ids0.p, rw0.p, st, V);
    for (int t = 5; t <= V; ++t) {
        const int n = t * TOPK;
        gate_router(a.w, x.p, N_EMBD, l.p, ids.p, rw.p, t, t, n, uids.p, umap.p, uw.p, st, tasks.p);
        Q4D_CK(cudaStreamSynchronize(st));
        const auto id = ids0.get(n);
        const auto prob = rw0.get(n);
        compare(t, "logits", l, l0.get(t * N_EXPERT));
        compare(t, "ids", ids, id);
        compare(t, "weights", rw, prob);
        std::vector<int32_t> experts(n, -1), map(n);
        std::vector<int> hits(n);
        std::vector<float> table(n * t);
        int count = 0;
        for (int i = 0; i < n; ++i) {
            int s = 0;
            while (s < count && experts[s] != id[i]) ++s;
            if (s == count) experts[count++] = id[i];
            map[i] = s;
            hits[s] |= 1 << (i / TOPK);
            table[s * t + i / TOPK] = prob[i];
        }
        compare(t, "uids", uids, experts);
        compare(t, "umap", umap, map);
        compare(t, "uw", uw, table);
        const auto queue = tasks.get(1)[0];
        if (expert_deep2_enabled()) {
            check(queue.count == count, t, "slot count");
            for (int s = 0; s < count; ++s) check(queue.masks[s] == hits[s], t, "slot mask");
        } else {
            std::vector<unsigned> expected, actual;
            for (int s = 0; s < count; ++s) {
                unsigned rows = 0, nh = 0;
                for (int r = 0; r < t; ++r) if (hits[s] & (1 << r)) {
                    rows |= r << (4 * nh++);
                    if (nh == 4) { expected.push_back((s << 24) | (nh << 16) | rows); nh = rows = 0; }
                }
                if (nh) expected.push_back((s << 24) | (nh << 16) | rows);
            }
            check(queue.count == (int) expected.size(), t, "group count");
            for (int j = 0; j < queue.count; ++j) {
                const auto g = queue.groups[j];
                actual.push_back((g.slot << 24) | (g.hits << 16) | g.rows);
            }
            std::sort(expected.begin(), expected.end());
            std::sort(actual.begin(), actual.end());
            check(actual == expected, t, "group entries");
        }
    }
}
}  // namespace

int main() {
    cudaStream_t st;
    Q4D_CK(cudaStreamCreate(&st));
    for (int in : {2048, 4096}) dense(in, st);
    for (int mode = 0; mode < 4; ++mode) router(mode, st);
    Q4D_CK(cudaStreamDestroy(st));
    std::printf("deep_check T=5..13 OK (%s)\n", expert_deep2_enabled() ? "masks" : "groups");
}
