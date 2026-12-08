// M3 第一步：验证 MTP 草稿层。主模型（自研引擎）贪心生成；每个位置 P 先让 MTP 连续草稿 D 步，
// 之后与主模型实际生成的 token 比较，统计逐位置命中率与每轮产出 E（链式，贪心）。
// 用法: q4d_mtpacc <shard1.gguf> [n_gen=256] [depth=3] ["user prompt"]
#include "q4d/decode.hpp"
#include "q4d/mtp.hpp"
#include "llama.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    const int n_gen = argc > 2 ? std::atoi(argv[2]) : 256;
    const int D = argc > 3 ? std::atoi(argv[3]) : 3;
    const std::string user = argc > 4 ? argv[4] : "Write a calm paragraph about a harbour town at dusk.";
    const std::string prompt = "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999; mp.load_mtp = true;
    static llama_model_tensor_buft_override ov[] = {{"per_layer_token_embd", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    mp.tensor_buft_overrides = ov;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = 4096; cp.n_ubatch = 512;
    llama_context* ctx = llama_init_from_model(model, cp);
    llama_set_embeddings_nextn(ctx, true, false);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    std::vector<llama_token> toks(prompt.size() + 16);
    const int N = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), toks.data(), (int) toks.size(), true, true);
    toks.resize(N);
    // 预填充时要拿到每个位置的 h：所有位置都要输出
    llama_batch b = llama_batch_init(N, 0, 1);
    for (int i = 0; i < N; ++i) { b.token[i] = toks[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
    b.n_tokens = N;
    if (llama_decode(ctx, b) != 0) { std::fprintf(stderr, "prefill failed\n"); return 1; }
    const float* lg = llama_get_logits_ith(ctx, N - 1);
    int next = 0; for (int i = 1; i < q4d::N_VOCAB; ++i) if (lg[i] > lg[next]) next = i;
    const int HW = q4d::HC * q4d::N_EMBD;
    std::vector<float> hrows((size_t) N * HW);
    for (int i = 0; i < N; ++i) {
        const float* h = llama_get_embeddings_nextn_ith(ctx, i);
        std::copy(h, h + HW, hrows.begin() + (size_t) i * HW);
    }

    q4d::ModelW w; q4d::load_model_views(model, w);
    q4d::Mtp mtp(w, 8192);
    if (const char* sv = std::getenv("Q4D_SUBVOCAB"); sv && *sv) {   // 草稿子词表：int32 小端 token id 列表
        std::vector<int32_t> ids;
        if (FILE* f = std::fopen(sv, "rb")) { int32_t v; while (std::fread(&v, 4, 1, f) == 1) ids.push_back(v); std::fclose(f); }
        if (ids.empty()) { std::fprintf(stderr, "cannot read subvocab %s\n", sv); return 1; }
        mtp.set_subvocab(ids);
        std::fprintf(stderr, "draft sub-vocab: %zu tokens\n", ids.size());
    }
    float* dh; Q4D_CK(cudaMalloc(&dh, (size_t) HW * 4)); Q4D_CK(cudaMemset(dh, 0, (size_t) HW * 4));
    // MTP 追赶提示：位置 p 处理 (x_p, h_{p-1})，h_{-1} = 0
    const auto t0 = std::chrono::steady_clock::now();
    for (int p = 0; p < N; ++p) {
        if (p > 0) Q4D_CK(cudaMemcpy(dh, hrows.data() + (size_t) (p - 1) * HW, (size_t) HW * 4, cudaMemcpyHostToDevice));
        mtp.step(toks[p], dh, false);
    }
    const double tcatch = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    // 当前：位置 P = N 的 token 是 next，h_{N-1} 为提示最后一行
    Q4D_CK(cudaMemcpy(dh, hrows.data() + (size_t) (N - 1) * HW, (size_t) HW * 4, cudaMemcpyHostToDevice));

    q4d::Decoder dec(w, 4096, q4d::Decoder::VMAX);
    dec.attach(ctx, N, std::vector<int32_t>(toks.begin(), toks.end()));
    std::vector<int> actual;               // actual[i] = 位置 N+i 的 token
    std::vector<std::vector<int>> drafts;  // drafts[i][k] = 在位置 N+i 草稿的第 k+1 个（预测位置 N+i+1+k）
    std::string text;
    double tdraft = 0;
    int x = next;
    for (int i = 0; i < n_gen; ++i) {
        actual.push_back(x);
        const int P = N + i;
        // 草稿：MTP 在 P 处理 (x_P, h_{P-1})，然后链式
        const auto ta = std::chrono::steady_clock::now();
        std::vector<int> dr;
        mtp.set_pos(P);
        int d = mtp.step(x, dh, true); dr.push_back(d);
        for (int k = 1; k < D; ++k) { d = mtp.step(d, mtp.r_dev(), true); dr.push_back(d); }
        tdraft += std::chrono::duration<double>(std::chrono::steady_clock::now() - ta).count();
        drafts.push_back(dr);
        // 主模型处理 x_P，得到 x_{P+1} 与 h_P
        const int y = dec.step(x);
        Q4D_CK(cudaMemcpy(dh, dec.h_dev(), (size_t) HW * 4, cudaMemcpyDeviceToDevice));
        char pc[128] = {0}; llama_token_to_piece(vocab, x, pc, 127, 0, true); text += pc;
        if (llama_vocab_is_eog(vocab, y)) { actual.push_back(y); break; }
        x = y;
    }
    // 统计：位置 i 的第 k 个草稿预测 actual[i+1+k]
    std::vector<int> hit(D, 0), tot(D, 0);
    double Esum = 0; int Ecnt = 0;
    for (size_t i = 0; i + 1 < actual.size(); ++i) {
        int run = 0; bool alive = true;
        for (int k = 0; k < D && i + 1 + k < actual.size(); ++k) {
            if (!alive) break;
            ++tot[k];
            if (drafts[i][k] == actual[i + 1 + k]) { ++hit[k]; ++run; } else alive = false;
        }
        if (i + D < actual.size()) { Esum += 1 + run; ++Ecnt; }
    }
    std::printf("%s\n----\nprompt %d tokens (MTP catch-up %.1f ms), generated %zu\n", text.c_str(), N, tcatch * 1e3, actual.size());
    for (int k = 0; k < D; ++k)
        std::printf("depth %d: conditional accept %.3f (%d/%d)\n", k + 1, tot[k] ? (double) hit[k] / tot[k] : 0.0, hit[k], tot[k]);
    std::printf("E (chain, depth %d) = %.3f ; MTP draft time %.3f ms per step\n", D, Ecnt ? Esum / Ecnt : 0.0, tdraft * 1e3 / (actual.size() * D));
    return 0;
}
