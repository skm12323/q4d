// 端到端 decode 测速：llama.cpp 预填充，自研引擎贪心生成 N 个 token（用自己的 argmax 继续），打印文本与 tok/s。
// 用法: q4d_bench <shard1.gguf> [n_gen=256] ["prompt"]
#include "q4d/decode.hpp"
#include "llama.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s shard1.gguf [n_gen] [prompt]\n", argv[0]); return 1; }
    const int n_gen = argc > 2 ? std::atoi(argv[2]) : 256;
    const std::string user = argc > 3 ? argv[3] : "Write a calm paragraph about a harbour town at dusk.";
    const std::string prompt = "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    static llama_model_tensor_buft_override ov[] = {{"per_layer_token_embd", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    mp.tensor_buft_overrides = ov;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = 512; cp.n_ubatch = 512;
    llama_context* ctx = llama_init_from_model(model, cp);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    std::vector<llama_token> toks(prompt.size() + 16);
    const int nt = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), toks.data(), (int) toks.size(), true, true);
    toks.resize(nt);
    llama_decode(ctx, llama_batch_get_one(toks.data(), nt));
    const float* lg = llama_get_logits_ith(ctx, -1);
    int next = 0; for (int i = 1; i < q4d::N_VOCAB; ++i) if (lg[i] > lg[next]) next = i;

    q4d::ModelW w; q4d::load_model_views(model, w);
    q4d::Decoder dec(w, 4096, q4d::Decoder::VMAX);
    dec.attach(ctx, nt, std::vector<int32_t>(toks.begin(), toks.end()));
    for (int i = 0; i < 3; ++i) { /* 预热：不推进外部状态，单独 attach 一次 */ }
    std::string text;
    auto piece = [&](int t) { char b[128] = {0}; llama_token_to_piece(vocab, t, b, 127, 0, true); return std::string(b); };
    text += piece(next);
    const auto t0 = std::chrono::steady_clock::now();
    int produced = 0;
    for (; produced < n_gen; ++produced) {
        next = dec.step(next);
        if (llama_vocab_is_eog(vocab, next)) { ++produced; break; }
        text += piece(next);
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%s\n----\nprompt %d tokens, generated %d tokens in %.3f s -> %.1f tok/s\n", text.c_str(), nt, produced, s, produced / s);
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
