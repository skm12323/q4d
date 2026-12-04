// M0 探针：验证"自研 decode 零拷贝读 llama.cpp 已加载的权重和状态"这条路走得通。
//   1. 用 libllama 加载 GGUF（全部层上 GPU，engram 表留在 CPU），统计各张量所在的 buffer
//   2. 抽查若干 CUDA 上的权重：从显存拷回前 N 字节，与 GGUF 文件同一偏移比较 -> 是否原始布局、无重排
//   3. 跑一次预填充，取循环状态 r_l/s_l 和 KV 视图的设备指针与形状
// 用法: q4d_probe <shard1.gguf> ["prompt"]
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <typeinfo>
#include <unordered_map>
#include <vector>
#include <set>
#include <functional>
// 探针专用：直接看 KV 的私有 layers（正式引擎会改用固定 commit 下的薄访问层）
#define private public
#include "llama.h"
#include "llama-model.h"
#include "llama-context.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#undef private

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static void tensor_info(const char* tag, const ggml_tensor* t) {
    if (!t) { std::printf("  %-14s (null)\n", tag); return; }
    std::printf("  %-14s %-28s type=%-6s ne=[%lld,%lld,%lld,%lld] nb1=%zu data=%p buf=%s\n", tag, t->name,
                ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2],
                (long long) t->ne[3], t->nb[1], t->data, t->buffer ? ggml_backend_buffer_name(t->buffer) : "-");
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s shard1.gguf [prompt]\n", argv[0]); return 1; }
    const char* path = argv[1];
    const std::string prompt = argc > 2 ? argv[2] : "The quick brown fox jumps over the lazy dog. Once upon a time,";

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    static llama_model_tensor_buft_override ov[] = {
        {"per_layer_token_embd", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    mp.tensor_buft_overrides = ov;
    llama_model* model = llama_model_load_from_file(path, mp);
    if (!model) { std::fprintf(stderr, "load failed\n"); return 1; }

    // ---- 1. 张量分布
    std::map<std::string, std::pair<int, size_t>> by_buf;
    for (auto& [name, t] : model->tensors_by_name) {
        auto& e = by_buf[t->buffer ? ggml_backend_buffer_name(t->buffer) : "none"];
        e.first++; e.second += ggml_nbytes(t);
    }
    std::printf("== tensors by buffer\n");
    for (auto& [b, e] : by_buf) std::printf("  %-24s %5d tensors %8.2f GB\n", b.c_str(), e.first, e.second / 1e9);

    // ---- 2. 原始布局抽查：显存字节 == 文件字节？
    gguf_init_params gp = {true, nullptr};
    gguf_context* g = gguf_init_from_file(path, gp);
    const size_t data_off = gguf_get_data_offset(g);
    FILE* fp = std::fopen(path, "rb");
    const char* probes[] = {"blk.0.attn_qkv_gate.weight", "blk.3.attn_q.weight", "blk.5.ffn_gate_exps.weight",
                            "blk.5.ffn_down_exps.weight", "blk.17.hc_attn_up.weight", "blk.20.ffn_gate_inp.weight",
                            "output.weight"};
    std::printf("== raw-layout check (first/last 4 KB of tensor, device vs file)\n");
    int bad = 0;
    for (const char* name : probes) {
        const ggml_tensor* t = nullptr;
        for (auto& [n, tt] : model->tensors_by_name) if (n == name) { t = tt; break; }
        const int64_t gi = gguf_find_tensor(g, name);
        if (!t || gi < 0) { std::printf("  %-30s missing\n", name); continue; }
        const size_t foff = data_off + gguf_get_tensor_offset(g, gi), nb = ggml_nbytes(t);
        const size_t n = nb < 4096 ? nb : 4096;
        bool same = true;
        for (size_t at : {(size_t) 0, nb - n}) {
            std::vector<unsigned char> dv(n), fv(n);
            ggml_backend_tensor_get(t, dv.data(), at, n);
            std::fseek(fp, (long) (foff + at), SEEK_SET);
            if (std::fread(fv.data(), 1, n, fp) != n) same = false;
            if (std::memcmp(dv.data(), fv.data(), n) != 0) same = false;
        }
        cudaPointerAttributes pa{}; cudaPointerGetAttributes(&pa, t->data);
        std::printf("  %-30s %-6s %9.2f MB  %s  ptr_type=%s\n", name, ggml_type_name(t->type), nb / 1e6,
                    same ? "IDENTICAL" : "DIFFERENT", pa.type == cudaMemoryTypeDevice ? "device" : "other");
        bad += !same;
    }
    std::fclose(fp); gguf_free(g);

    // ---- 3. 预填充后取状态
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 8192; cp.n_batch = 512; cp.n_ubatch = 512;
    llama_context* ctx = llama_init_from_model(model, cp);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    std::vector<llama_token> toks(prompt.size() + 16);
    const int nt = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), toks.data(), (int) toks.size(), true, false);
    toks.resize(nt > 0 ? nt : 0);
    if (llama_decode(ctx, llama_batch_get_one(toks.data(), (int) toks.size())) != 0) { std::fprintf(stderr, "decode failed\n"); return 1; }
    llama_synchronize(ctx);
    std::printf("== after prefill of %d tokens\n", nt);
    llama_memory_i* mem = ctx->get_memory();
    auto* hyb = dynamic_cast<llama_memory_hybrid*>(mem);
    std::printf("  memory type: %s\n", hyb ? "llama_memory_hybrid (or subclass)" : typeid(*mem).name());
    if (hyb) {
        llama_memory_recurrent* rec = hyb->get_mem_recr();
        for (int il : {0, 1, 2}) {
            char tag[32];
            std::snprintf(tag, sizeof tag, "r_l[%d]", il); tensor_info(tag, rec->r_l[il]);
            std::snprintf(tag, sizeof tag, "s_l[%d]", il); tensor_info(tag, rec->s_l[il]);
        }
        llama_kv_cache* kv = hyb->get_mem_attn();
        std::printf("  kv layers: %zu, v_trans=%d\n", kv->layers.size(), (int) kv->v_trans);
        for (auto& L : kv->layers) {
            if (L.il != 3 && L.il != 39 && L.il != 40) continue;
            char tag[32];
            std::snprintf(tag, sizeof tag, "K L%u", L.il); tensor_info(tag, L.k);
            std::snprintf(tag, sizeof tag, "V L%u", L.il); tensor_info(tag, L.v);
        }
    }
    const float* logits = llama_get_logits_ith(ctx, -1);
    int best = 0; for (int i = 1; i < llama_vocab_n_tokens(vocab); ++i) if (logits[i] > logits[best]) best = i;
    char piece[64] = {0}; llama_token_to_piece(vocab, best, piece, sizeof piece - 1, 0, true);
    std::printf("  argmax next token: %d '%s'\n", best, piece);

    llama_free(ctx); llama_model_free(model); llama_backend_free();
    std::printf("== raw-layout mismatches: %d\n", bad);
    return bad ? 2 : 0;
}
