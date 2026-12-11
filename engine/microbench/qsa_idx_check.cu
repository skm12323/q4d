// Standalone CUDA test. Include the implementation to launch the frozen
// reference kernels and public dispatch in the same process and graph.
#include "../src/q4d/qsa_idx.cu"
#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <numeric>
#include <random>
#include <vector>

using namespace q4d;

template <typename T>
struct Buffer {
    T* p;
    size_t bytes;
    explicit Buffer(size_t n) : bytes(n * sizeof(T)) { Q4D_CK(cudaMallocManaged(&p, bytes)); }
    ~Buffer() { Q4D_CK(cudaFree(p)); }
    Buffer(const Buffer&) = delete;
};

struct Replay {
    cudaStream_t stream;
    cudaGraphExec_t graph;
    template <class F> explicit Replay(F record) {
        Q4D_CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        Q4D_CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        record(stream);
        cudaGraph_t captured;
        Q4D_CK(cudaStreamEndCapture(stream, &captured));
        Q4D_CK(cudaGraphInstantiate(&graph, captured, 0));
        Q4D_CK(cudaGraphDestroy(captured));
    }
    void run() {
        Q4D_CK(cudaGraphLaunch(graph, stream));
        Q4D_CK(cudaStreamSynchronize(stream));
    }
    ~Replay() {
        Q4D_CK(cudaGraphExecDestroy(graph));
        Q4D_CK(cudaStreamDestroy(stream));
    }
};

template <class T> void compare(const Buffer<T>& ref, const Buffer<T>& got, int rows, int p,
                                const char* what, int pattern = 0) {
    if (!std::memcmp(ref.p, got.p, ref.bytes)) return;
    for (size_t i = 0; i < ref.bytes / sizeof(T); ++i) {
        if (!std::memcmp(ref.p + i, got.p + i, sizeof(T))) continue;
        unsigned expected, actual;
        static_assert(sizeof(T) == sizeof(expected));
        std::memcpy(&expected, ref.p + i, sizeof(T));
        std::memcpy(&actual, got.p + i, sizeof(T));
        std::fprintf(stderr, "%s: T=%d pos=%d pattern=%d element=%zu old=%08x new=%08x\n",
                     what, rows, p, pattern, i, expected, actual);
        std::exit(1);
    }
}

void select_cpu(const float* scores, int p, int* cells, int* count) {
    const int pools = (p + 1) / KPOOL, top = std::min(pools, IDX_WINNERS);
    std::vector<int> ids(pools);
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + top, ids.end(), [&](int a, int b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });
    std::sort(ids.begin(), ids.begin() + top);
    int n = 0;
    for (int j = 0; j < top; ++j)
        for (int k = 0; k < KPOOL; ++k) cells[n++] = ids[j] * KPOOL + k;
    for (int t = 0; t < (p + 1) % KPOOL; ++t) cells[n++] = p - t;
    *count = n;
}

void check_select(std::mt19937& rng, int rows, int capacity) {
    const int stride = idx_score_stride(capacity);
    Buffer<float> scores(idx_score_elements(capacity, rows));
    Buffer<int> pos(2), ref(rows * IDX_CELL_STRIDE), got(rows * IDX_CELL_STRIDE);
    Buffer<int> nref(rows * IDX_COUNT_STRIDE), ngot(rows * IDX_COUNT_STRIDE);
    Replay graph([&](cudaStream_t st) {
        for (auto* b : {&got, &ngot}) Q4D_CK(cudaMemsetAsync(b->p, 0xa5, b->bytes, st));
        idx_select(scores.p, pos.p, capacity, got.p, ngot.p, st, rows);
    });
    for (int pattern = 0; pattern < 9; ++pattern) {
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < capacity; ++j) {
                float& s = scores.p[r * stride + j];
                switch (pattern) {
                    case 0: s = std::uniform_real_distribution<float>(-4.f, 11.f)(rng); break;
                    case 1: s = j % 2 ? 0.f : -0.f; break;
                    case 2: s = float(rng() % 5); break;
                    case 3: s = float(j); break;
                    case 4: s = -float(j); break;
                    case 5: s = j % 97 == 0 ? 2.f : 0.f; break;
                    case 6: s = j % 521 == r ? 1.f : -INFINITY; break;
                    case 7: s = j >= capacity - IDX_WINNERS ? INFINITY : -1.f; break;
                    default: { // Common exponent and leading mantissa bits
                        uint32_t bits = 0x3f800000u + (rng() & 1023u);
                        std::memcpy(&s, &bits, sizeof(s));
                    }
                }
            }
        }
        for (int p : {0, 2046, 2047, 2051, 2062, 8191, 16382, 32767, 98304,
                      IDX_CLUSTER_POOLS * KPOOL - 3, 65536 * KPOOL + 1, 131072 * KPOOL - 1,
                      capacity * KPOOL - rows}) {
            if (p + rows > capacity * KPOOL) continue;
            pos.p[0] = p;
            graph.run();
            std::memset(ref.p, 0xa5, ref.bytes);
            std::memset(nref.p, 0xa5, nref.bytes);
            for (int r = 0; r < rows; ++r)
                select_cpu(scores.p + r * stride, p + r, ref.p + r * IDX_CELL_STRIDE, nref.p + r * IDX_COUNT_STRIDE);
            compare(nref, ngot, rows, p, "counts", pattern);
            compare(ref, got, rows, p, "cells", pattern);
        }
    }
}

void check_score(std::mt19937& rng) {
    constexpr int capacity = IDX_MAX_POOLS * KPOOL;
    Buffer<uint16_t> cache(size_t(capacity) * 256);
    Buffer<float> query(VMAX_DEEP * IDX_HEADS * IDX_DIM);
    Buffer<int> pos(2);
    // Fill only pooled halves, including the cells on either side of a split.
    // Each physical row gets different finite binary16 values.
    for (int c = 0; c < capacity; ++c)
        for (int d = 0; d < IDX_DIM; ++d)
            cache.p[size_t(c) * 256 + IDX_DIM + d] = (rng() & 0x83ffu) | ((8u + rng() % 14u) << 10);
    for (size_t i = 0; i < query.bytes / sizeof(float); ++i)
        query.p[i] = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
    for (int rows = 1; rows <= VMAX_DEEP; ++rows) {
        const int split = capacity / 2 + rows % KPOOL;
        const uint16_t* base = split ? cache.p + size_t(capacity - split) * 256 : nullptr;
        Buffer<uint16_t> compact(size_t(split / KPOOL) * IDX_DIM);
        Buffer<float> ref(rows * IDX_MAX_POOLS), got(rows * IDX_MAX_POOLS);
        Replay graph([&](cudaStream_t st) {
            Q4D_CK(cudaMemsetAsync(ref.p, 0xa5, ref.bytes, st));
            Q4D_CK(cudaMemsetAsync(got.p, 0xa5, got.bytes, st));
            q4d_launch(rows == 1 ? k_idx_score<false, false> : k_idx_score<true, false>, dim3((IDX_MAX_POOLS + 7) / 8, rows),
                       256, 0, st, query.p, pos.p, base, split, cache.p, ref.p, IDX_MAX_POOLS, base, 0);
            idx_gather_pooled(base, split / KPOOL, compact.p, st);
            idx_score(query.p, pos.p, base, split, cache.p, IDX_MAX_POOLS, got.p, st, rows, compact.p, split / KPOOL);
        });
        for (int p : {0, 2047, 2050, 8190, 32765, 98301, split - 1, capacity - rows}) {
            pos.p[0] = p;
            graph.run();
            compare(ref, got, rows, p, "scores");
        }
    }
}

template <class Kernel> void resources(const char* name, Kernel kernel) {
    cudaFuncAttributes attr{};
    Q4D_CK(cudaFuncGetAttributes(&attr, kernel));
    std::printf("%s: regs/thread=%d local/thread=%zu static shared/CTA=%zu\n",
                name, attr.numRegs, attr.localSizeBytes, attr.sharedSizeBytes);
}

int main() {
    for (auto name : {"Q4D_IDXSEL_OLD", "Q4D_IDXSEL_OLD2", "Q4D_IDXSCORE_OLD"}) {
        if (const char* v = std::getenv(name); v && v[0] == '1') {
            std::fprintf(stderr, "Unset %s to compare new dispatch with the reference.\n", name);
            return 2;
        }
    }
    resources("select_cluster", k_idx_select_cluster<SelectStage::Direct>);
    resources("select_shard", k_idx_select_cluster<SelectStage::Shard>);
    resources("select_merge", k_idx_select_cluster<SelectStage::Merge>);
    resources("score_tiled", k_idx_score_tiled<true>);
    std::mt19937 rng(0x514153);
    for (int rows : {1, 6, 13})
        for (int capacity : {IDX_CLUSTER_POOLS, IDX_CLUSTER_POOLS + 1, 131075, IDX_MAX_POOLS})
            check_select(rng, rows, capacity);
    check_score(rng);
    std::puts("PASS: cells and counts match CPU top-k through 262144 pools; compact scores match direct score bits");
}
