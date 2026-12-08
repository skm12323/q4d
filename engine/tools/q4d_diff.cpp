// M1 逐层对齐：同一进程里，先让自研引擎前向一个 token（从 llama.cpp 预填充后的状态出发），
// 再让 llama.cpp 解码同一个 token，用 cb_eval 抓它的同名中间张量，逐个比较。之后两边都喂 llama 的 argmax，
// 继续 N 步，比较每步的 argmax 与 logits。
// 用法: q4d_diff <shard1.gguf> [n_steps=16] ["prompt"]
#include "q4d/decode.hpp"
#include "q4d/gemv.hpp"
#include <cstdlib>
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>
#include <algorithm>

struct Capture {
    bool active = false;
    std::set<std::string> want;
    std::map<std::string, std::vector<float>> got;
    std::map<std::string, int> count;
    std::string key(const std::string& n) {
        const int c = ++count[n];
        return c == 1 ? n : n + "#" + std::to_string(c);
    }
    void reset() { got.clear(); count.clear(); }
};

static bool cb_eval(ggml_tensor* t, bool ask, void* ud) {
    auto* cap = (Capture*) ud;
    if (!cap->active) return false;
    if (!cap->want.count(t->name)) return false;
    if (ask) return true;
    const std::string k = cap->key(t->name);
    const int64_t n = ggml_nelements(t);
    std::vector<float> v(n);
    if (t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
        ggml_backend_tensor_get(t, v.data(), 0, n * 4);
    } else if (t->type == GGML_TYPE_F16 && ggml_is_contiguous(t)) {
        std::vector<ggml_fp16_t> h(n); ggml_backend_tensor_get(t, h.data(), 0, n * 2);
        for (int64_t i = 0; i < n; ++i) v[i] = ggml_fp16_to_fp32(h[i]);
    } else if (t->type == GGML_TYPE_I32 && ggml_is_contiguous(t)) {
        ggml_backend_tensor_get(t, v.data(), 0, n * 4);   // 原样保存比特，读时按 int32 解释
    } else {
        std::fprintf(stderr, "  (skip %s: type %s contiguous=%d)\n", t->name, ggml_type_name(t->type), (int) ggml_is_contiguous(t));
        return true;
    }
    cap->got[k] = std::move(v);
    return true;
}

struct Cmp { double rel, maxabs, cos; };
static Cmp compare(const std::vector<float>& a, const std::vector<float>& b) {
    double d2 = 0, b2 = 0, a2 = 0, ab = 0, mx = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) a[i] - b[i];
        d2 += d * d; b2 += (double) b[i] * b[i]; a2 += (double) a[i] * a[i]; ab += (double) a[i] * b[i];
        mx = std::max(mx, std::fabs(d));
    }
    return {std::sqrt(d2 / std::max(b2, 1e-30)), mx, ab / std::sqrt(std::max(a2 * b2, 1e-30))};
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s shard1.gguf [n_steps] [prompt]\n", argv[0]); return 1; }
    const int n_steps = argc > 2 ? std::atoi(argv[2]) : 16;
    std::string prompt = argc > 3 ? argv[3] :
        "<|im_start|>user\nWrite a short paragraph about the history of the printing press.<|im_end|>\n<|im_start|>assistant\n";
    if (!prompt.empty() && prompt[0] == '@') {   // @文件：用文件内容做用户消息（长上下文测试）
        FILE* f = std::fopen(prompt.c_str() + 1, "rb");
        if (!f) { std::perror("prompt file"); return 1; }
        std::string body; char buf[4096]; size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) body.append(buf, n);
        std::fclose(f);
        prompt = "<|im_start|>user\n" + body + "\n\nSummarize the text above in three sentences.<|im_end|>\n<|im_start|>assistant\n";
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    static llama_model_tensor_buft_override ov[] = {{"per_layer_token_embd", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    mp.tensor_buft_overrides = ov;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;

    Capture cap;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 16384; cp.n_batch = 16384; cp.n_ubatch = 512;
    cp.cb_eval = cb_eval; cp.cb_eval_user_data = &cap;
    llama_context* ctx = llama_init_from_model(model, cp);
    const llama_vocab* vocab = llama_model_get_vocab(model);

    std::vector<llama_token> toks(prompt.size() + 16);
    int nt = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), toks.data(), (int) toks.size(), true, true);
    toks.resize(nt);
    if (llama_decode(ctx, llama_batch_get_one(toks.data(), nt)) != 0) { std::fprintf(stderr, "prefill failed\n"); return 1; }
    auto argmax_host = [&](const float* l) { int b = 0; for (int i = 1; i < q4d::N_VOCAB; ++i) if (l[i] > l[b]) b = i; return b; };
    llama_token next = argmax_host(llama_get_logits_ith(ctx, -1));
    std::printf("prompt %d tokens; first next token %d\n", nt, next);

    q4d::ModelW w;
    q4d::load_model_views(model, w);
    if (std::getenv("Q4D_EMULATE_Q8")) { q4d::gemv_set_emulate_q8(true); std::printf("emulating q8_1 activations\n"); }
    q4d::Decoder dec(w, 1024, q4d::Decoder::VMAX);
    std::vector<int32_t> hist(toks.begin(), toks.end());
    dec.attach(ctx, nt, hist);

    // 自研侧的张量
    std::map<std::string, std::vector<float>> mine; std::map<std::string, int> mcount;
    dec.on_tensor = [&](const std::string& name, const float* d, int n) {
        const int c = ++mcount[name];
        const std::string k = c == 1 ? name : name + "#" + std::to_string(c);
        std::vector<float> v(n); Q4D_CK(cudaMemcpy(v.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost));
        mine[k] = std::move(v);
        size_t p = name.rfind('-'); cap.want.insert(name);
        (void) p;
    };

    const bool tf = std::getenv("Q4D_TF") != nullptr;
    if (tf) {
        std::printf("== teacher-forced per-layer mode (llama first, engine injected with reference inputs)\n");
        // 第一遍：引擎只为收集名字（不计入对比），随后重新 attach
        dec.step(next);
        dec.attach(ctx, nt, hist);
        for (int il = 0; il < q4d::N_LAYER; ++il) cap.want.insert("ffn_moe_topk-" + std::to_string(il));
        cap.reset(); cap.active = true;
        llama_batch b0 = llama_batch_get_one(&next, 1);
        if (llama_decode(ctx, b0) != 0) return 1;
        llama_synchronize(ctx); cap.active = false;
        mine.clear(); mcount.clear();
        std::map<std::string, int> icount;
        dec.on_inject = [&](const std::string& name, float* d, int n) {
            const int c = ++icount[name];
            const std::string k = c == 1 ? name : name + "#" + std::to_string(c);
            auto it = cap.got.find(k);
            if (it == cap.got.end() || (int) it->second.size() != n) return false;
            Q4D_CK(cudaMemcpy(d, it->second.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
            return true;
        };
        dec.step(next);
        std::printf("%-4s %-12s %-12s %-12s %-12s %-12s  %s\n", "L", "hc_mixed", "attn/lin_out", "hc_mixed#2", "ffn_out", "l_last", "router ids (ours | ref)");
        auto rel = [&](const std::string& k) -> double {
            auto a = mine.find(k); auto b = cap.got.find(k);
            if (a == mine.end() || b == cap.got.end()) return -1;
            return compare(a->second, b->second).rel;
        };
        for (int il = 0; il < q4d::N_LAYER; ++il) {
            const std::string s = "-" + std::to_string(il);
            const double ao = q4d::is_qsa(il) ? rel("attn_output" + s) : rel("linear_attn_out" + s);
            std::string ids;
            auto a = mine.find("ffn_moe_topk" + s); auto b = cap.got.find("ffn_moe_topk" + s);
            if (a != mine.end()) { std::vector<int> x(a->second.begin(), a->second.end()); std::sort(x.begin(), x.end()); for (int v : x) ids += std::to_string(v) + " "; }
            ids += "| ";
            if (b != cap.got.end()) { std::vector<int> x; const int32_t* p = (const int32_t*) b->second.data(); for (size_t i = 0; i < b->second.size(); ++i) x.push_back(p[i]); std::sort(x.begin(), x.end()); for (int v : x) ids += std::to_string(v) + " "; }
            std::printf("%-4d %-12.2e %-12.2e %-12.2e %-12.2e %-12.2e  %s\n", il, rel("hc_mixed" + s), ao, rel("hc_mixed" + s + "#2"),
                        rel("ffn_out" + s), rel("l_last" + s), ids.c_str());
        }
        std::printf("result_norm %.2e  result_output %.2e\n", rel("result_norm"), rel("result_output"));
        return 0;
    }
    int agree = 0;
    std::vector<float> lg(q4d::N_VOCAB);
    for (int step = 0; step < n_steps; ++step) {
        const bool detail = step == 0;
        mine.clear(); mcount.clear();
        if (!detail) dec.on_tensor = nullptr;
        const int32_t my_tok = dec.step(next);
        Q4D_CK(cudaMemcpy(lg.data(), dec.logits_dev(), q4d::N_VOCAB * 4, cudaMemcpyDeviceToHost));

        cap.reset(); cap.active = detail || true;
        if (!detail) { cap.want = {"result_output"}; }
        llama_batch b = llama_batch_get_one(&next, 1);
        if (llama_decode(ctx, b) != 0) { std::fprintf(stderr, "decode failed\n"); return 1; }
        llama_synchronize(ctx);
        cap.active = false;
        const float* ref = llama_get_logits_ith(ctx, -1);
        const llama_token ref_tok = argmax_host(ref);
        std::vector<float> refv(ref, ref + q4d::N_VOCAB);
        const Cmp c = compare(lg, refv);
        agree += my_tok == ref_tok;
        char piece[64] = {0}; llama_token_to_piece(vocab, ref_tok, piece, 63, 0, true);
        std::printf("step %2d pos %d: ours %6d ref %6d %s  logits rel %.2e cos %.6f  '%s'\n", step, nt + step, my_tok,
                    ref_tok, my_tok == ref_tok ? "OK  " : "DIFF", c.rel, c.cos, piece);

        if (detail) {
            std::printf("---- per-tensor (step 0)\n%-26s %10s %10s %10s\n", "tensor", "rel_l2", "max_abs", "cos");
            for (auto& [k, v] : mine) {
                auto it = cap.got.find(k);
                if (it == cap.got.end()) { std::printf("%-26s   (no reference)\n", k.c_str()); continue; }
                const Cmp t = compare(v, it->second);
                std::printf("%-26s %10.2e %10.2e %10.6f%s\n", k.c_str(), t.rel, t.maxabs, t.cos,
                            v.size() != it->second.size() ? "  SIZE MISMATCH" : "");
            }
        }
        next = ref_tok;
    }
    std::printf("argmax agreement: %d / %d\n", agree, n_steps);
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
