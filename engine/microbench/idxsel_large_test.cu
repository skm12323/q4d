// 大池数选块（k_idx_select_cl<·, 8, 1024>，最多 IDX_MAX_POOLS 池）对拍：CPU 参考 + 小池数时与默认 kernel 对比 + 计时。
// nvcc -O3 -arch=sm_120a -std=c++20 --expt-relaxed-constexpr -I engine/src/q4d engine/microbench/idxsel_large_test.cu -o /tmp/idxsel_large
#include "../src/q4d/qsa_idx.cu"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace q4d;

static unsigned key_h(float f) { unsigned u; std::memcpy(&u, &f, 4); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }

static void cpu_ref(const float* sc, int p, std::vector<int32_t>& cells) {
    const int nv = (p + 1) / KPOOL, ntail = (p + 1) % KPOOL, ntop = std::min(nv, IDX_TOPK / KPOOL);
    cells.clear();
    std::vector<int> sel;
    if (nv <= IDX_TOPK / KPOOL) { for (int j = 0; j < nv; ++j) sel.push_back(j); }
    else {
        std::vector<int> idx(nv);
        for (int j = 0; j < nv; ++j) idx[j] = j;
        std::nth_element(idx.begin(), idx.begin() + ntop, idx.end(), [&](int a, int b) {
            const unsigned ka = key_h(sc[a]), kb = key_h(sc[b]);
            return ka != kb ? ka > kb : a < b;
        });
        sel.assign(idx.begin(), idx.begin() + ntop);
        std::sort(sel.begin(), sel.end());
    }
    for (int j : sel) for (int k = 0; k < KPOOL; ++k) cells.push_back(KPOOL * j + k);
    for (int t = 0; t < ntail; ++t) cells.push_back(p - t);
}

static bool g_fast = false;
static void launch_large(int rows, const float* sc, const int32_t* pn, int32_t* cells, int32_t* nc) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(8, rows); cfg.blockDim = dim3(1024);
    cudaLaunchAttribute at[1]{};
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 8; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    if (g_fast) Q4D_CK(cudaLaunchKernelEx(&cfg, rows > 1 ? k_idx_select_fast<true> : k_idx_select_fast<false>, sc, pn, cells, nc, 0));
    else Q4D_CK(cudaLaunchKernelEx(&cfg, rows > 1 ? k_idx_select_cl<true, 8, 1024> : k_idx_select_cl<false, 8, 1024>, sc, pn, cells, nc));
}

int main(int argc, char** argv) {
    g_fast = argc > 1 && argv[1][0] == 'f';
    std::printf("kernel: %s\n", g_fast ? "k_idx_select_fast" : "k_idx_select_cl");
    {
        cudaFuncAttributes fa{};
        Q4D_CK(cudaFuncGetAttributes(&fa, k_idx_select_cl<true, 8, 1024>));
        std::printf("k_idx_select_cl<8,1024>: regs %d local %zu B smem %zu B\n", fa.numRegs, fa.localSizeBytes, fa.sharedSizeBytes);
    }
    const int RMAX = 13;
    float* d_sc; int32_t *d_pn, *d_c, *d_n, *d_c2, *d_n2;
    Q4D_CK(cudaMalloc(&d_sc, sizeof(float) * (size_t) IDX_MAX_POOLS * RMAX));
    Q4D_CK(cudaMalloc(&d_pn, 64));
    Q4D_CK(cudaMalloc(&d_c, 4 * IDX_CELL_STRIDE * RMAX)); Q4D_CK(cudaMalloc(&d_n, 4 * IDX_COUNT_STRIDE * RMAX));
    Q4D_CK(cudaMalloc(&d_c2, 4 * IDX_CELL_STRIDE * RMAX)); Q4D_CK(cudaMalloc(&d_n2, 4 * IDX_COUNT_STRIDE * RMAX));
    std::mt19937 rng(77);
    std::vector<float> h((size_t) IDX_MAX_POOLS * RMAX);
    std::vector<int32_t> hc(IDX_CELL_STRIDE * RMAX), hn(IDX_COUNT_STRIDE * RMAX), hc2(IDX_CELL_STRIDE * RMAX), hn2(IDX_COUNT_STRIDE * RMAX), ref;
    const int nvs[] = {100, 512, 513, 2000, 32767, 32768, 32769, 65536, 100000, 200000, 262000, 262140};
    const char* dn[] = {"uniform", "ties", "allzero", "incr", "decr", "fewdistinct", "negzero"};
    int tests = 0, fails = 0, xfails = 0;
    for (int nv : nvs)
        for (int dist = 0; dist < 7; ++dist)
            for (int rows : {1, 13}) {
                for (size_t i = 0; i < h.size(); ++i) {
                    const size_t j = i % IDX_MAX_POOLS;
                    float v;
                    switch (dist) {
                        case 0: v = std::uniform_real_distribution<float>(0.f, 8.f)(rng); break;
                        case 1: v = (float) (rng() % 64) * 0.125f; break;
                        case 2: v = 0.f; break;
                        case 3: v = (float) j * 1e-3f; break;
                        case 4: v = 300.f - (float) j * 1e-3f; break;
                        case 5: v = (rng() % 7 == 0) ? 3.5f : (rng() % 3 ? 0.f : 1.25f); break;
                        default: v = (rng() & 1) ? -0.f : (rng() % 5 ? 0.f : 2.f); break;
                    }
                    h[i] = v;
                }
                Q4D_CK(cudaMemcpy(d_sc, h.data(), 4 * h.size(), cudaMemcpyHostToDevice));
                int32_t pn[2] = {nv * 4 - 1 + (int) (rng() % 4) - (rows - 1), 0};
                if (pn[0] + rows > IDX_MAX_POOLS * KPOOL) pn[0] = IDX_MAX_POOLS * KPOOL - rows - 1;
                Q4D_CK(cudaMemcpy(d_pn, pn, 8, cudaMemcpyHostToDevice));
                launch_large(rows, d_sc, d_pn, d_c, d_n);
                Q4D_CK(cudaDeviceSynchronize());
                Q4D_CK(cudaMemcpy(hc.data(), d_c, 4 * hc.size(), cudaMemcpyDeviceToHost));
                Q4D_CK(cudaMemcpy(hn.data(), d_n, 4 * hn.size(), cudaMemcpyDeviceToHost));
                bool ok = true;
                for (int r = 0; r < rows && ok; ++r) {
                    cpu_ref(h.data() + (size_t) r * IDX_MAX_POOLS, pn[0] + r, ref);
                    if ((int) ref.size() != hn[r * IDX_COUNT_STRIDE]) { ok = false; std::printf("FAIL n nv=%d %s rows=%d r=%d %zu vs %d\n", nv, dn[dist], rows, r, ref.size(), hn[r * IDX_COUNT_STRIDE]); break; }
                    for (size_t i = 0; i < ref.size(); ++i)
                        if (ref[i] != hc[r * IDX_CELL_STRIDE + i]) { ok = false; std::printf("FAIL cell nv=%d %s rows=%d r=%d i=%zu %d vs %d\n", nv, dn[dist], rows, r, i, ref[i], hc[r * IDX_CELL_STRIDE + i]); break; }
                }
                ++tests; fails += !ok;
                // 小池数：与默认（small）路径对比
                if (pn[0] + rows <= IDX_SMALL_POOLS * KPOOL) {
                    idx_select(d_sc, d_pn, d_c2, d_n2, 0, rows, 0);
                    Q4D_CK(cudaDeviceSynchronize());
                    Q4D_CK(cudaMemcpy(hc2.data(), d_c2, 4 * hc2.size(), cudaMemcpyDeviceToHost));
                    Q4D_CK(cudaMemcpy(hn2.data(), d_n2, 4 * hn2.size(), cudaMemcpyDeviceToHost));
                    for (int r = 0; r < rows; ++r) {
                        const int n = hn[r * IDX_COUNT_STRIDE];
                        if (n != hn2[r * IDX_COUNT_STRIDE] || std::memcmp(&hc[r * IDX_CELL_STRIDE], &hc2[r * IDX_CELL_STRIDE], 4 * n)) { ++xfails; std::printf("XFAIL small-vs-large nv=%d %s rows=%d r=%d\n", nv, dn[dist], rows, r); break; }
                    }
                }
            }
    std::printf("large select: %d tests, %d fails, %d small-vs-large mismatches\n", tests, fails, xfails);
    // 计时
    for (size_t i = 0; i < h.size(); ++i) h[i] = std::uniform_real_distribution<float>(0.f, 8.f)(rng);
    Q4D_CK(cudaMemcpy(d_sc, h.data(), 4 * h.size(), cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int nv : {24000, 65536, 131072, 262000})
        for (int rows : {1, 13}) {
            int32_t pn[2] = {nv * 4 - rows, 0};
            Q4D_CK(cudaMemcpy(d_pn, pn, 8, cudaMemcpyHostToDevice));
            for (int it = 0; it < 20; ++it) launch_large(rows, d_sc, d_pn, d_c, d_n);
            cudaEventRecord(e0);
            for (int it = 0; it < 200; ++it) launch_large(rows, d_sc, d_pn, d_c, d_n);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1);
            std::printf("large select nv=%6d rows=%2d: %.2f us\n", nv, rows, ms * 5);
        }
    std::printf(fails + xfails ? "RESULT FAIL\n" : "RESULT PASS\n");
    return 0;
}
