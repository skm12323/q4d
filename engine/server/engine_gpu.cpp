// 真引擎：模型常驻，llama.cpp 做预填充，q4d 的 SpecLoop 做投机解码。
// 与 q4d_spec 的差别：
//  - 缓冲与 graph 只建一次。attach 时 base 固定在 base quantum 的整数倍（≤ 64K 上下文时恒为 0），提示的 KV 拷进引擎自己的 tail，
//    所以换提示长度不用重新捕获 graph；
//  - 预填充只向 llama 要每块最后一行的 logits（q4d_spec 要了每个 token 的全词表 logits）；
//  - token 在生成过程中经 pinned 主机内存流出。
#include "engine.hpp"
#include "q4d/decode.hpp"
#include "q4d/kernels.cuh"
#include "q4d/mtp.hpp"
#include "q4d/qsa_idx.cuh"
#include "q4d/spec_loop.hpp"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace q4d_server {
namespace {

using clock_t_ = std::chrono::steady_clock;
double ms_since(clock_t_::time_point t) { return std::chrono::duration<double, std::milli>(clock_t_::now() - t).count(); }

constexpr int HW = q4d::HC * q4d::N_EMBD;   // 每个位置的 h（主干残差）float 数

class GpuEngine : public Engine {
public:
    bool init(const EngineOptions& o) {
        opt_ = o;
        llama_backend_init();
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 999; mp.load_mtp = true;
        // PLE 表整张读进 CUDA pinned 主机内存，GPU 常驻循环原地读
        static llama_model_tensor_buft_override ov[] = {{"per_layer_token_embd", nullptr}, {nullptr, nullptr}};
        ov[0].buft = ggml_backend_cuda_host_buffer_type();
        mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
        mp.tensor_buft_overrides = ov;
        model_ = llama_model_load_from_file(o.model.c_str(), mp);
        if (!model_) { std::fprintf(stderr, "cannot load %s\n", o.model.c_str()); return false; }
        vocab_ = llama_model_get_vocab(model_);
        for (int t = 0; t < q4d::N_VOCAB; ++t) if (llama_vocab_is_eog(vocab_, t)) eog_.push_back(t);

        // ≤ 64K：整段上下文都放 tail（base 恒为 0）。更长：base 取 32K 的整数倍，跨过倍数时才重新捕获 graph
        const int ctx = o.ctx / q4d::KPOOL * q4d::KPOOL;
        const int quantum = ctx <= 65536 ? ctx : 32768;
        max_out_ = std::min(ctx, 32768);
        const int slack = 2 * q4d::VMAX_DEEP + 6;   // 最后一轮的验证窗口可以越过输出上限
        max_tail_ = ctx <= 65536 ? ctx + slack : quantum + max_out_ + slack;
        ctx_ = ctx;
        const int last_base = (ctx - 1) / quantum * quantum;
        if (last_base + max_tail_ > q4d::IDX_MAX_POOLS * q4d::KPOOL) {
            std::fprintf(stderr, "--ctx %d is too large, use at most %d\n", o.ctx, q4d::IDX_MAX_POOLS * q4d::KPOOL - max_tail_);
            return false;
        }

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = ctx + 64; cp.n_batch = o.ubatch; cp.n_ubatch = o.ubatch;
        lctx_ = llama_init_from_model(model_, cp);
        if (!lctx_) { std::fprintf(stderr, "cannot create llama context (%d tokens)\n", ctx); return false; }
        llama_set_embeddings_nextn(lctx_, true, false);   // 每个位置都要 h（给 MTP 补算），与 logits 标志无关

        q4d::load_model_views(model_, w_);
        mtp_ = std::make_unique<q4d::Mtp>(w_, ctx + 64);
        if (!o.subvocab.empty()) {
            std::vector<int32_t> ids;
            if (FILE* f = std::fopen(o.subvocab.c_str(), "rb")) { int32_t v; while (std::fread(&v, 4, 1, f) == 1) ids.push_back(v); std::fclose(f); }
            if (ids.empty()) { std::fprintf(stderr, "cannot read subvocab %s\n", o.subvocab.c_str()); return false; }
            mtp_->set_subvocab(ids);
        }
        for (int k = 0; k < 2; ++k) {
            Q4D_CK(cudaMalloc(&d_h_[k], (size_t) o.ubatch * HW * 4));
            Q4D_CK(cudaMallocHost(&h_h_[k], (size_t) o.ubatch * HW * 4));
        }
        Q4D_CK(cudaMalloc(&d_hprev_, (size_t) HW * 4));
        hlast_.resize(HW);
        batch_ = llama_batch_init(o.ubatch, 0, 1);

        // 先按深验证建；剩余显存放不下 SpecLoop 的表与 graph 时退回浅验证（与 q4d_spec 相同的规则）
        int depth = o.depth;
        const int lookup = q4d::SpecLoop::lookup_depth(depth);
        dec_ = std::make_unique<q4d::Decoder>(w_, max_tail_, std::max(depth, lookup) + 1);
        size_t fr = 0, tot = 0; Q4D_CK(cudaMemGetInfo(&fr, &tot));
        const size_t need = ggml_nbytes(w_.tok_embd) + ((size_t) 512 << 20);
        if (dec_->verify_rows() > q4d::Decoder::VMAX && fr < need) {
            std::fprintf(stderr, "q4d: free %zu MiB < %zu MiB, using shallow verify (slower); lower --ctx to avoid this\n", fr >> 20, need >> 20);
            dec_.reset();
            depth = std::min(depth, q4d::Decoder::VMAX - 1);
            dec_ = std::make_unique<q4d::Decoder>(w_, max_tail_, std::max(depth, std::min(lookup, q4d::Decoder::VMAX - 1)) + 1);
        }
        quantum_ = quantum;
        dec_->set_base_quantum(quantum_);
        loop_ = std::make_unique<q4d::SpecLoop>(*dec_, *mtp_, w_, depth, max_out_, eog_);
        loop_->enable_streaming();
        depth_ = depth;
        Q4D_CK(cudaMemGetInfo(&fr, &tot));
        std::fprintf(stderr, "q4d: context %d, tail %d, base quantum %d, verify rows %d, free VRAM %zu MiB\n", ctx_, max_tail_, quantum_,
                     dec_->verify_rows(), fr >> 20);
        return true;
    }
    ~GpuEngine() override {
        loop_.reset(); dec_.reset(); mtp_.reset();
        if (batch_.token) llama_batch_free(batch_);
        for (int k = 0; k < 2; ++k) { if (d_h_[k]) cudaFree(d_h_[k]); if (h_h_[k]) cudaFreeHost(h_h_[k]); }
        if (d_hprev_) cudaFree(d_hprev_);
        if (lctx_) llama_free(lctx_);
        if (model_) llama_model_free(model_);
    }

    int context() const override { return ctx_; }
    std::string description() const override {
        return "q4d, Qwen4-35B-A3B UD-Q4_K_XL, greedy, speculative (MTP depth " + std::to_string(depth_) + " + lookup), PLE table in host RAM";
    }
    std::vector<int32_t> tokenize(const std::vector<Segment>& prompt) override {
        std::vector<int32_t> out;
        for (const auto& s : prompt) {
            std::vector<llama_token> t(s.text.size() + 8);
            int n = llama_tokenize(vocab_, s.text.c_str(), (int) s.text.size(), t.data(), (int) t.size(), false, s.control);
            if (n < 0) { t.resize(-n); n = llama_tokenize(vocab_, s.text.c_str(), (int) s.text.size(), t.data(), (int) t.size(), false, s.control); }
            out.insert(out.end(), t.begin(), t.begin() + std::max(0, n));
        }
        return out;
    }
    std::string piece(int32_t token) override {
        char buf[256];
        int n = llama_token_to_piece(vocab_, token, buf, sizeof buf, 0, true);
        if (n >= 0) return std::string(buf, n);
        std::string s(-n, '\0');
        n = llama_token_to_piece(vocab_, token, s.data(), (int) s.size(), 0, true);
        s.resize(std::max(0, n));
        return s;
    }

    bool generate(const std::vector<int32_t>& prompt, int max_new, const std::function<bool(const int32_t*, int)>& on_tokens,
                  GenStats& s, std::string& error) override {
        s = GenStats{};
        s.prompt_tokens = (int) prompt.size();
        if (prompt.empty() || (int) prompt.size() >= ctx_) { error = "prompt length out of range"; return false; }
        auto t0 = clock_t_::now();
        int32_t first;
        if (!prefill(prompt, first)) { error = "prefill failed"; return false; }
        s.prompt_ms = ms_since(t0);
        // 首个 token 来自预填充的 logits，立刻交出；后面的由投机循环产生
        t0 = clock_t_::now();
        if (is_eog(first)) { s.hit_eog = true; return true; }
        s.completion_tokens = 1;
        max_new = std::min({max_new, ctx_ - (int) prompt.size(), max_out_});
        if (!on_tokens(&first, 1) || max_new == 1) return true;
        attach(prompt);
        loop_->start(prompt, first, d_hprev_);
        int seen = 0;
        const int n = loop_->run_stream(max_new, [&](const int32_t* t, int k) {
            if (seen == 0) { ++t; --k; seen = 1; }   // 循环输出的第 0 个就是 first
            while (k > 0 && is_eog(t[k - 1])) { --k; s.hit_eog = true; }
            if (k <= 0) return true;
            seen += k; s.completion_tokens += k;
            return on_tokens(t, k);
        });
        s.cycles = loop_->cycles();
        s.gen_ms = ms_since(t0);
        if (n < 0) { error = "out of context"; return false; }
        return true;
    }

    bool self_test(const std::vector<int32_t>& prompt, int n, std::string& report) override {
        std::vector<int32_t> streamed; GenStats s; std::string err;
        // 连续两次：第二次复用第一次的 graph 与缓冲，必须得到同样的输出
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<int32_t> out;
            if (!generate(prompt, n, [&](const int32_t* t, int k) { out.insert(out.end(), t, t + k); return true; }, s, err)) { report = "generate failed: " + err; return false; }
            if (pass && out != streamed) { report = "second run differs from the first"; return false; }
            streamed = out;
        }
        // 参考：同一预填充状态，base = 整个提示（q4d_spec 的做法）与 base = quantum 两种 attach，单步贪心
        int32_t first;
        if (!prefill(prompt, first)) { report = "prefill failed"; return false; }
        const size_t W = q4d::N_VOCAB;
        std::vector<int32_t> ref[2]; std::vector<float> logits[2];
        const int steps = (int) std::min<size_t>(streamed.size(), 64);
        for (int mode = 0; mode < 2; ++mode) {
            dec_->set_base_quantum(mode ? quantum_ : 0);
            dec_->attach(lctx_, (int) prompt.size(), prompt);
            int32_t x = first;
            for (int i = 0; i < n && !is_eog(x); ++i) {
                ref[mode].push_back(x);
                x = dec_->step(x);
                if (i < steps) {
                    logits[mode].resize((size_t) (i + 1) * W);
                    Q4D_CK(cudaMemcpy(logits[mode].data() + (size_t) i * W, dec_->logits_dev(), W * 4, cudaMemcpyDeviceToHost));
                }
            }
        }
        dec_->set_base_quantum(quantum_);
        const bool bits = logits[0].size() == logits[1].size() && !std::memcmp(logits[0].data(), logits[1].data(), logits[0].size() * 4);
        const bool same = ref[0] == ref[1], stream_ok = streamed == ref[0];
        char b[256];
        std::snprintf(b, sizeof b, "prompt %zu tokens: attach modes logits %s over %d steps, tokens %s; streamed %zu vs greedy %zu tokens %s; %.1f tok/s",
                      prompt.size(), bits ? "bit-identical" : "DIFFER", steps, same ? "identical" : "DIFFER", streamed.size(), ref[0].size(),
                      stream_ok ? "(STREAM == GREEDY)" : "(MISMATCH)", s.gen_ms > 0 ? (s.completion_tokens - 1) * 1e3 / s.gen_ms : 0.0);
        report = b;
        return bits && same && stream_ok;
    }

private:
    bool is_eog(int32_t t) const { return std::binary_search(eog_.begin(), eog_.end(), t); }

    // llama 跑提示；与下一块重叠地把 h 交给 MTP 写它自己的 KV。first = 提示之后的贪心 token
    bool prefill(const std::vector<int32_t>& toks, int32_t& first) {
        const int N = (int) toks.size(), U = opt_.ubatch;
        llama_memory_clear(llama_get_memory(lctx_), false);
        mtp_->set_pos(0);
        std::fill(hlast_.begin(), hlast_.end(), 0.f);   // h_{-1} = 0
        std::thread worker;
        bool ok = true;
        for (int s0 = 0, k = 0; s0 < N && ok; s0 += U, k ^= 1) {
            const int nb = std::min(U, N - s0);
            for (int i = 0; i < nb; ++i) {
                batch_.token[i] = toks[s0 + i]; batch_.pos[i] = s0 + i; batch_.n_seq_id[i] = 1; batch_.seq_id[i][0] = 0;
                batch_.logits[i] = i == nb - 1;
            }
            batch_.n_tokens = nb;
            ok = llama_decode(lctx_, batch_) == 0;
            if (worker.joinable()) worker.join();
            if (!ok) break;
            // 位置 s0+i 的 MTP 输入是 h_{s0+i-1}
            const float* h = llama_get_embeddings_nextn_ith(lctx_, 0);   // 非 masked：按 token 下标连续存放
            if (!h) { ok = false; break; }
            std::copy(hlast_.begin(), hlast_.end(), h_h_[k]);
            std::copy(h, h + (size_t) (nb - 1) * HW, h_h_[k] + HW);
            std::copy(h + (size_t) (nb - 1) * HW, h + (size_t) nb * HW, hlast_.begin());
            if (s0 + nb == N) {
                const float* lg = llama_get_logits_ith(lctx_, nb - 1);
                if (!lg) { ok = false; break; }
                first = (int32_t) (std::max_element(lg, lg + q4d::N_VOCAB) - lg);
            }
            worker = std::thread([this, &toks, s0, nb, k] {
                Q4D_CK(cudaMemcpy(d_h_[k], h_h_[k], (size_t) nb * HW * 4, cudaMemcpyHostToDevice));
                mtp_->prefill(toks.data() + s0, d_h_[k], nb);
            });
        }
        if (worker.joinable()) worker.join();
        return ok;
    }
    void attach(const std::vector<int32_t>& prompt) {
        dec_->attach(lctx_, (int) prompt.size(), prompt);
        mtp_->set_pos((int) prompt.size());
        Q4D_CK(cudaMemcpy(d_hprev_, hlast_.data(), (size_t) HW * 4, cudaMemcpyHostToDevice));
    }

    EngineOptions opt_;
    llama_model* model_ = nullptr;
    const llama_vocab* vocab_ = nullptr;
    llama_context* lctx_ = nullptr;
    llama_batch batch_{};
    q4d::ModelW w_;
    std::unique_ptr<q4d::Mtp> mtp_;
    std::unique_ptr<q4d::Decoder> dec_;
    std::unique_ptr<q4d::SpecLoop> loop_;
    std::vector<int32_t> eog_;   // 升序
    std::vector<float> hlast_;
    float *d_h_[2] = {}, *h_h_[2] = {}, *d_hprev_ = nullptr;
    int ctx_ = 0, max_tail_ = 0, max_out_ = 0, quantum_ = 0, depth_ = 0;
};

}  // namespace

std::unique_ptr<Engine> make_engine(const EngineOptions& o) {
    auto e = std::make_unique<GpuEngine>();
    if (!e->init(o)) return nullptr;
    return e;
}

}  // namespace q4d_server
