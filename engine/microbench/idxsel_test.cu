// 索引器选块 / 多行打分：新旧 kernel 逐位对拍 + 计时。
// nvcc -O3 -arch=sm_120a -std=c++17 -I engine/src/q4d engine/microbench/idxsel_test.cu -o /tmp/idxsel_test
#include "../src/q4d/qsa_idx.cu"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace q4d;

static void launch_cl(int C, bool multi, int rows, const float* sc, const int32_t* pn, int32_t* cells, int32_t* nc) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(C, rows); cfg.blockDim = dim3(512);
    cudaLaunchAttribute at[1]{};
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = C; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    auto k = C == 8 ? (multi ? k_idx_select_cl<true, 8, 512> : k_idx_select_cl<false, 8, 512>)
                    : (multi ? k_idx_select_cl<true, 4, 512> : k_idx_select_cl<false, 4, 512>);
    Q4D_CK(cudaLaunchKernelEx(&cfg, k, sc, pn, cells, nc));
}
static void launch_rs(bool multi, int rows, const float* sc, const int32_t* pn, int32_t* cells, int32_t* nc) {
    if (multi) k_idx_select_rs<true><<<dim3(1, rows), 1024>>>(sc, pn, cells, nc);
    else k_idx_select_rs<false><<<1, 1024>>>(sc, pn, cells, nc);
}

int main() {
    const int RMAX = 13;
    float* d_sc; int32_t *d_pn, *d_c0, *d_c1, *d_n0, *d_n1;
    Q4D_CK(cudaMalloc(&d_sc, sizeof(float) * IDX_MAX_POOLS * RMAX));
    Q4D_CK(cudaMalloc(&d_pn, 64));
    Q4D_CK(cudaMalloc(&d_c0, 4 * IDX_CELL_STRIDE * RMAX)); Q4D_CK(cudaMalloc(&d_c1, 4 * IDX_CELL_STRIDE * RMAX));
    Q4D_CK(cudaMalloc(&d_n0, 4 * IDX_COUNT_STRIDE * RMAX)); Q4D_CK(cudaMalloc(&d_n1, 4 * IDX_COUNT_STRIDE * RMAX));
    std::mt19937 rng(1234);
    const int nvs[] = {300, 512, 513, 600, 2000, 4095, 4096, 4097, 8191, 12000, 24000, 32000};
    const char* dn[] = {"uniform", "ties", "allzero", "incr", "decr", "fewdistinct", "negzero"};
    int fails = 0, tests = 0;
    std::vector<float> h(IDX_MAX_POOLS * RMAX);
    std::vector<int32_t> c0(IDX_CELL_STRIDE * RMAX), c1(IDX_CELL_STRIDE * RMAX), n0(IDX_COUNT_STRIDE * RMAX), n1(IDX_COUNT_STRIDE * RMAX);
    for (int nv : nvs)
        for (int dist = 0; dist < 7; ++dist)
            for (int rows : {1, 6, 13}) {
                if (nv + (rows + 3) / 4 + 1 > IDX_MAX_POOLS) continue;
                for (size_t i = 0; i < h.size(); ++i) {
                    const size_t j = i % IDX_MAX_POOLS;
                    float v;
                    switch (dist) {
                        case 0: v = std::uniform_real_distribution<float>(0.f, 8.f)(rng); break;
                        case 1: v = (float) (rng() % 64) * 0.125f; break;
                        case 2: v = 0.f; break;
                        case 3: v = (float) j * 1e-3f; break;
                        case 4: v = 100.f - (float) j * 1e-3f; break;
                        case 5: v = (rng() % 7 == 0) ? 3.5f : (rng() % 3 ? 0.f : 1.25f); break;
                        default: v = (rng() & 1) ? -0.f : (rng() % 5 ? 0.f : 2.f); break;
                    }
                    h[i] = v;
                }
                Q4D_CK(cudaMemcpy(d_sc, h.data(), 4 * h.size(), cudaMemcpyHostToDevice));
                int32_t pn[2] = {nv * 4 - 1 + (int) (rng() % 4), 0};   // p+1 = 4nv + (0..3)
                Q4D_CK(cudaMemcpy(d_pn, pn, 8, cudaMemcpyHostToDevice));
                const bool multi = rows > 1;
                for (int C : {8, 4}) {
                    Q4D_CK(cudaMemset(d_c0, 0xff, 4 * IDX_CELL_STRIDE * RMAX)); Q4D_CK(cudaMemset(d_c1, 0xff, 4 * IDX_CELL_STRIDE * RMAX));
                    launch_rs(multi, rows, d_sc, d_pn, d_c0, d_n0);
                    launch_cl(C, multi, rows, d_sc, d_pn, d_c1, d_n1);
                    Q4D_CK(cudaDeviceSynchronize());
                    Q4D_CK(cudaMemcpy(c0.data(), d_c0, 4 * c0.size(), cudaMemcpyDeviceToHost));
                    Q4D_CK(cudaMemcpy(c1.data(), d_c1, 4 * c1.size(), cudaMemcpyDeviceToHost));
                    Q4D_CK(cudaMemcpy(n0.data(), d_n0, 4 * n0.size(), cudaMemcpyDeviceToHost));
                    Q4D_CK(cudaMemcpy(n1.data(), d_n1, 4 * n1.size(), cudaMemcpyDeviceToHost));
                    bool ok = true;
                    for (int r = 0; r < rows && ok; ++r) {
                        const int a = n0[r * IDX_COUNT_STRIDE], b = n1[r * IDX_COUNT_STRIDE];
                        if (a != b) { ok = false; printf("FAIL n nv=%d %s rows=%d C=%d r=%d: %d vs %d\n", nv, dn[dist], rows, C, r, a, b); break; }
                        for (int i = 0; i < a; ++i)
                            if (c0[r * IDX_CELL_STRIDE + i] != c1[r * IDX_CELL_STRIDE + i]) {
                                ok = false; printf("FAIL cell nv=%d %s rows=%d C=%d r=%d i=%d: %d vs %d\n", nv, dn[dist], rows, C, r, i,
                                                   c0[r * IDX_CELL_STRIDE + i], c1[r * IDX_CELL_STRIDE + i]);
                                break;
                            }
                    }
                    ++tests; fails += !ok;
                }
            }
    printf("select: %d tests, %d fails\n", tests, fails);

    // 计时（uniform 分数，不经 graph，含启动）
    for (size_t i = 0; i < h.size(); ++i) h[i] = std::uniform_real_distribution<float>(0.f, 8.f)(rng);
    Q4D_CK(cudaMemcpy(d_sc, h.data(), 4 * h.size(), cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int nv : {2000, 8000, 24000, 32000})
        for (int rows : {1, 13}) {
            int32_t pn[2] = {nv * 4 + 1, 0};
            Q4D_CK(cudaMemcpy(d_pn, pn, 8, cudaMemcpyHostToDevice));
            float ms[3];
            for (int v = 0; v < 3; ++v) {
                for (int it = 0; it < 20; ++it) v == 0 ? launch_rs(rows > 1, rows, d_sc, d_pn, d_c0, d_n0) : launch_cl(v == 1 ? 8 : 4, rows > 1, rows, d_sc, d_pn, d_c1, d_n1);
                cudaEventRecord(e0);
                for (int it = 0; it < 200; ++it) v == 0 ? launch_rs(rows > 1, rows, d_sc, d_pn, d_c0, d_n0) : launch_cl(v == 1 ? 8 : 4, rows > 1, rows, d_sc, d_pn, d_c1, d_n1);
                cudaEventRecord(e1); cudaEventSynchronize(e1);
                cudaEventElapsedTime(&ms[v], e0, e1);
            }
            printf("select nv=%5d rows=%2d: rs %.2f us  cl8 %.2f us  cl4 %.2f us\n", nv, rows, ms[0] * 5, ms[1] * 5, ms[2] * 5);
        }

    // 多行打分对拍 + 计时
    const int CTX = IDX_MAX_POOLS * KPOOL;
    uint16_t* d_tail; float *d_qi, *d_s0, *d_s1;
    Q4D_CK(cudaMalloc(&d_tail, (size_t) CTX * 256 * 2));
    Q4D_CK(cudaMalloc(&d_qi, 4 * RMAX * IDX_HEADS * IDX_DIM));
    Q4D_CK(cudaMalloc(&d_s0, 4 * IDX_MAX_POOLS * RMAX)); Q4D_CK(cudaMalloc(&d_s1, 4 * IDX_MAX_POOLS * RMAX));
    {
        std::vector<uint16_t> ht((size_t) CTX * 256);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& x : ht) { __half hv = __float2half(nd(rng)); x = *reinterpret_cast<uint16_t*>(&hv); }
        Q4D_CK(cudaMemcpy(d_tail, ht.data(), ht.size() * 2, cudaMemcpyHostToDevice));
        std::vector<float> hq(RMAX * IDX_HEADS * IDX_DIM);
        for (auto& x : hq) x = nd(rng) * 0.3f;
        Q4D_CK(cudaMemcpy(d_qi, hq.data(), 4 * hq.size(), cudaMemcpyHostToDevice));
    }
    int sfail = 0;
    for (int nv : {500, 600, 8000, 24000, 32000})
        for (int rows : {2, 6, 13}) {
            if (nv + 4 > IDX_MAX_POOLS) continue;
            int32_t pn[2] = {nv * 4 - 1 - (rows > 6 ? 5 : 0), 0};
            Q4D_CK(cudaMemcpy(d_pn, pn, 8, cudaMemcpyHostToDevice));
            Q4D_CK(cudaMemset(d_s0, 0, 4 * IDX_MAX_POOLS * RMAX)); Q4D_CK(cudaMemset(d_s1, 0, 4 * IDX_MAX_POOLS * RMAX));
            const int blocks = (IDX_MAX_POOLS + 7) / 8;
            k_idx_score<true><<<dim3(blocks, rows), 256>>>(d_qi, d_pn, nullptr, 0, d_tail, d_s0);
            const int b2 = std::min((IDX_MAX_POOLS + 63) / 64, 170 * 6);
            k_idx_score_rows<8><<<b2, 256>>>(d_qi, d_pn, nullptr, 0, d_tail, d_s1, rows);
            Q4D_CK(cudaDeviceSynchronize());
            std::vector<float> a(IDX_MAX_POOLS * RMAX), b(IDX_MAX_POOLS * RMAX);
            Q4D_CK(cudaMemcpy(a.data(), d_s0, 4 * a.size(), cudaMemcpyDeviceToHost));
            Q4D_CK(cudaMemcpy(b.data(), d_s1, 4 * b.size(), cudaMemcpyDeviceToHost));
            int bad = 0;
            for (int r = 0; r < rows; ++r) {
                const int nvr = (pn[0] + r + 1) / KPOOL;
                if (nvr <= IDX_TOPK / KPOOL) continue;
                for (int j = 0; j < nvr; ++j)
                    if (memcmp(&a[r * IDX_MAX_POOLS + j], &b[r * IDX_MAX_POOLS + j], 4)) ++bad;
            }
            if (bad) { printf("FAIL score nv=%d rows=%d bad=%d\n", nv, rows, bad); ++sfail; }
            float m0, m1;
            for (int v = 0; v < 2; ++v) {
                cudaEventRecord(e0);
                for (int it = 0; it < 100; ++it)
                    v == 0 ? (void) k_idx_score<true><<<dim3(blocks, rows), 256>>>(d_qi, d_pn, nullptr, 0, d_tail, d_s0)
                           : (void) k_idx_score_rows<8><<<b2, 256>>>(d_qi, d_pn, nullptr, 0, d_tail, d_s1, rows);
                cudaEventRecord(e1); cudaEventSynchronize(e1);
                cudaEventElapsedTime(v == 0 ? &m0 : &m1, e0, e1);
            }
            printf("score nv=%5d rows=%2d: old %.2f us  rows %.2f us\n", nv, rows, m0 * 10, m1 * 10);
        }
    printf("score fails: %d\n", sfail);
    printf(fails + sfail ? "RESULT FAIL\n" : "RESULT PASS\n");
    return 0;
}
