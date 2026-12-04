// int8 GEMV 基准与正确性：真实权重（llama.cpp 加载），对照 FP32 row_dot 在 q8_1 量化-反量化激活上的结果；
// 检查批不变（T=1 与 T=4/8 第 0 列逐位相同）；测 T=1/2/4/8 的时间与有效带宽。
// 用法: gemv8_bench <shard1.gguf>
#include "q4d/model.hpp"
#include "q4d/gemv.hpp"
#include "q4d/gemv8.hpp"
#include "q4d/kernels.cuh"
#include "llama.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace q4d;

struct Case { std::string name; WView w; int n_mat; bool experts; };

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    static llama_model_tensor_buft_override ov[] = {{"per_layer_token_embd", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    mp.tensor_buft_overrides = ov;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    ModelW W; load_model_views(model, W);
    int q6l = -1; for (int il = 0; il < N_LAYER; ++il) if (W.L[il].down_exps.type == WType::Q6_K) { q6l = il; break; }
    std::vector<Case> cases = {
        {"exp gate Q4_K 2048->512 x8", W.L[0].gate_exps, 8, true},
        {"exp down Q5_K 512->2048 x8", W.L[0].down_exps, 8, true},
        {"exp down Q6_K 512->2048 x8", W.L[q6l < 0 ? 0 : q6l].down_exps, 8, true},
        {"gdn qkv Q8_0 2048->12288", W.L[0].qkv_gate, 1, false},
        {"ssm_out Q8_0 4096->2048", W.L[0].ssm_out, 1, false},
        {"hc up Q8_0 256->8192", W.L[0].hc_attn.up, 1, false},
        {"lm head Q6_K 2048->248320", W.output, 1, false},
    };
    cudaStream_t st; Q4D_CK(cudaStreamCreate(&st));
    std::mt19937 rng(1); std::normal_distribution<float> nd(0.f, 1.f);
    const int TMAX = 8;
    float *dx, *dqdq, *dy_ref, *dy8, *dy8b, *dd, *ds; int8_t* dq; int32_t* dids;
    Q4D_CK(cudaMalloc(&dx, TMAX * 8192 * 4)); Q4D_CK(cudaMalloc(&dqdq, 8192 * 4));
    Q4D_CK(cudaMalloc(&dy_ref, 8 * 248320 * 4)); Q4D_CK(cudaMalloc(&dy8, TMAX * 8 * 248320 * 4)); Q4D_CK(cudaMalloc(&dy8b, TMAX * 8 * 248320 * 4));
    Q4D_CK(cudaMalloc(&dq, TMAX * 8192)); Q4D_CK(cudaMalloc(&dd, TMAX * 256 * 4)); Q4D_CK(cudaMalloc(&ds, TMAX * 256 * 4));
    Q4D_CK(cudaMalloc(&dids, 8 * 4));
    const int32_t ids[8] = {3, 17, 40, 77, 101, 150, 201, 255};
    Q4D_CK(cudaMemcpy(dids, ids, sizeof ids, cudaMemcpyHostToDevice));
    G8Job* djobs; Q4D_CK(cudaMalloc(&djobs, 16 * sizeof(G8Job)));
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    std::printf("%-30s %4s %10s %10s %9s %9s %s\n", "case", "T", "us", "GB/s", "rel_err", "max_rel", "batch-invariant");
    for (auto& c : cases) {
        const int in = c.w.in, out = c.w.out;
        std::vector<float> hx((size_t) TMAX * in);
        for (auto& v : hx) v = nd(rng);
        Q4D_CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        // 参考：列 0，FP32 row_dot 在 qdq 激活上
        q8_qdq(dx, dqdq, in, st);
        for (int k = 0; k < c.n_mat; ++k) {
            GemvArgs a; a.w = c.w; a.x = dqdq; a.y = dy_ref + (size_t) k * out; if (c.experts) { a.mat_ids = dids; a.mat_slot = k; }
            gemv(a, st);
        }
        std::vector<float> ref((size_t) c.n_mat * out);
        Q4D_CK(cudaMemcpy(ref.data(), dy_ref, ref.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<float> col0_T1;
        for (int T : {1, 2, 4, 8}) {
            quant_q8(dx, in, T, in, dq, dd, ds, st);
            std::vector<G8Job> jobs;
            for (int k = 0; k < c.n_mat; ++k) {
                G8Job j; j.w = c.w.p; j.type = c.w.type; j.in = in; j.out = out; j.row_bytes = c.w.row_bytes; j.mat_bytes = c.w.mat_bytes;
                if (c.experts) { j.mat_ids = dids; j.mat_slot = k; }
                j.xq = dq; j.xd = dd; j.xs = ds; j.y = dy8 + (size_t) k * out; j.ldy = c.n_mat * out; j.wpr = g8_wpr(in);
                jobs.push_back(j);
            }
            Q4D_CK(cudaMemcpy(djobs, jobs.data(), jobs.size() * sizeof(G8Job), cudaMemcpyHostToDevice));
            const int mb = g8_blocks(jobs[0]);
            gemv8_batch(djobs, (int) jobs.size(), mb, T, st);
            Q4D_CK(cudaStreamSynchronize(st));
            const int reps = c.name.find("lm head") != std::string::npos ? 20 : 200;
            cudaEventRecord(e0, st);
            for (int r = 0; r < reps; ++r) gemv8_batch(djobs, (int) jobs.size(), mb, T, st);
            cudaEventRecord(e1, st); cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1);
            const double us = ms * 1e3 / reps;
            const double bytes = (double) c.n_mat * out * c.w.row_bytes;
            std::vector<float> y((size_t) c.n_mat * out);
            Q4D_CK(cudaMemcpy(y.data(), dy8, y.size() * 4, cudaMemcpyDeviceToHost));   // 列 0
            double e2 = 0, r2 = 0, mx = 0, scale = 0;
            for (size_t i = 0; i < y.size(); ++i) scale = std::max(scale, (double) std::fabs(ref[i]));
            for (size_t i = 0; i < y.size(); ++i) {
                const double d = (double) y[i] - ref[i]; e2 += d * d; r2 += (double) ref[i] * ref[i];
                mx = std::max(mx, std::fabs(d) / scale);
            }
            bool inv = true;
            if (T == 1) col0_T1 = y; else inv = std::memcmp(col0_T1.data(), y.data(), y.size() * 4) == 0;
            std::printf("%-30s %4d %10.2f %10.1f %9.2e %9.2e %s\n", c.name.c_str(), T, us, bytes / us / 1e3, std::sqrt(e2 / r2), mx,
                        T == 1 ? "-" : (inv ? "yes" : "NO"));
        }
        // 旧 FP32 GEMV 的 T=1 时间（对照）
        cudaEventRecord(e0, st);
        const int reps = c.name.find("lm head") != std::string::npos ? 20 : 200;
        for (int r = 0; r < reps; ++r)
            for (int k = 0; k < c.n_mat; ++k) {
                GemvArgs a; a.w = c.w; a.x = dx; a.y = dy_ref + (size_t) k * out; if (c.experts) { a.mat_ids = dids; a.mat_slot = k; }
                gemv(a, st);
            }
        cudaEventRecord(e1, st); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        std::printf("%-30s %4s %10.2f %10.1f   (old fp32 gemv, %s)\n", "", "old", ms * 1e3 / reps,
                    (double) c.n_mat * out * c.w.row_bytes / (ms * 1e3 / reps) / 1e3, c.n_mat > 1 ? "one launch per matrix" : "1 launch");
    }
    return 0;
}
