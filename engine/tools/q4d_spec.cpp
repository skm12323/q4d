// M3：投机解码端到端（主机驱动的循环）。先跑普通贪心作参考，再跑 MTP 投机，检查逐 token 一致并测速。
// 用法: q4d_spec <shard1.gguf> [n_gen=256] [depth=2] ["user prompt"]
#include "q4d/decode.hpp"
#include "q4d/kernels.cuh"
#include "q4d/mtp.hpp"
#include "q4d/spec_loop.hpp"
#include "q4d/qsa_idx.cuh"
#include "llama.h"
#include <cuda_profiler_api.h>
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <chrono>
#include <thread>
#include <memory>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// The throughput suites only check greedy tokens. Exercise every accept index
// with a rejected suffix, and compare every output bit to ordinary decoding.
static bool check_verify(q4d::Decoder& dec, llama_context* ctx, const std::vector<int32_t>& hist, int32_t first) {
    constexpr int V = q4d::VMAX_DEEP, H = q4d::HC * q4d::N_EMBD, W = q4d::N_VOCAB;
    std::vector<float> hidden(2 * V * H), logits(2 * V * W), h(H), l(W);
    int32_t tokens[2 * V + 1] = {first}, out[V];
    auto reset = [&] { dec.attach(ctx, (int)hist.size(), hist); };
    // Independent oracle even when both step and verify would use the same cache.
    dec.attach(ctx, (int)hist.size(), hist, false);
    for (int p = 0; p < 2 * V; ++p) {
        tokens[p + 1] = dec.step(tokens[p]);
        Q4D_CK(cudaMemcpy(&hidden[p * H], dec.h_dev(), H * sizeof(float), cudaMemcpyDeviceToHost));
        Q4D_CK(cudaMemcpy(&logits[p * W], dec.logits_dev(), W * sizeof(float), cudaMemcpyDeviceToHost));
    }
    auto matches_reference = [&](int p, int32_t token, const float* hidden_dev, const float* logits_dev) {
        Q4D_CK(cudaMemcpy(h.data(), hidden_dev, H * sizeof(float), cudaMemcpyDeviceToHost));
        Q4D_CK(cudaMemcpy(l.data(), logits_dev, W * sizeof(float), cudaMemcpyDeviceToHost));
        return token == tokens[p + 1] && !std::memcmp(h.data(), &hidden[p * H], H * sizeof(float)) &&
               !std::memcmp(l.data(), &logits[p * W], W * sizeof(float));
    };
    auto compare = [&](int p, int rows) {
        dec.verify(tokens + p, rows, out);
        for (int r = 0; r < rows; ++r) {
            if (!matches_reference(p + r, out[r], dec.hrow_dev(r), dec.verify_logits_dev(r))) {
                std::fprintf(stderr, "verify differs from step: offset %d T %d row %d\n", p, rows, r);
                return false;
            }
        }
        return true;
    };
    for (int t = 1; t <= V; ++t) {
        reset();
        if (!compare(0, t)) return false;
    }
    // Compare raw S and conv history too: quantization in the downstream
    // layers can hide a one-bit replay error. Keep one reference prefix in RAM.
    constexpr size_t S = q4d::GDN_STATE_SIZE, C = q4d::GDN_CONV_HISTORY_SIZE;
    std::vector<float> expected, scratch(std::max(S, C));
    auto gdn_state = [&](bool save, int t, int a) {
        if (save) expected.clear();
        size_t offset = 0;
        for (int il = 0; il < q4d::N_LAYER; ++il) {
            if (q4d::is_qsa(il)) continue;
            for (bool history : {false, true}) {
                const size_t n = history ? C : S;
                const float* src = history ? dec.gdn_history_dev(il) : dec.gdn_state_dev(il);
                if (save) expected.resize(offset + n);
                float* dst = save ? expected.data() + offset : scratch.data();
                Q4D_CK(cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyDeviceToHost));
                if (!save && std::memcmp(dst, expected.data() + offset, n * sizeof(float))) {
                    std::fprintf(stderr, "GDN %s differs after commit: T %d a %d layer %d\n",
                                 history ? "history" : "S", t, a, il);
                    return false;
                }
                offset += n;
            }
        }
        return true;
    };
    for (int a = 0; a < V; ++a) {
        reset();
        for (int p = 0; p <= a; ++p) {
            const int32_t token = dec.step(tokens[p]);
            if (!matches_reference(p, token, dec.h_dev(), dec.logits_dev())) {
                std::fprintf(stderr, "step differs from direct base KV at offset %d\n", p);
                return false;
            }
        }
        gdn_state(true, 1, a);
        for (int t = a + 1; t <= V; ++t) {
            reset();
            int32_t trial[V];
            std::copy_n(tokens, t, trial);
            for (int r = a + 1; r < t; ++r) trial[r] = (trial[r] + 1) % W;
            dec.verify(trial, t, out);
            dec.commit(a);
            if (!gdn_state(false, t, a)) return false;
            // Both windows start at the same committed slot, which may be >= 5.
            if (!compare(a + 1, 4) || !compare(a + 1, V)) {
                std::fprintf(stderr, "after commit: T %d a %d\n", t, a);
                return false;
            }
        }
    }
    // Start in slot 12: row 0 checkpoints slot 13 and three recorded
    // updates occupy slots 0..2. Compare the expanded slot directly.
    reset();
    for (int p = 0; p < V - 1 + 4; ++p) dec.step(tokens[p]);
    gdn_state(true, 1, 3);
    reset();
    dec.verify(tokens, V - 1, out);
    dec.commit(V - 2);
    dec.verify(tokens + V - 1, V, out);
    dec.commit(3);
    if (!gdn_state(false, V, 3)) return false;
    std::puts("verify T=1..13: logits, hidden states and all prefix commits match step bitwise");
    std::puts("committed GDN S and convolution histories match step bitwise (including ring wrap)");
    return true;
}

static void memdbg(const char* where) {
    if (!std::getenv("Q4D_MEM_DBG")) return;
    size_t fr = 0, tot = 0; Q4D_CK(cudaMemGetInfo(&fr, &tot));
    size_t st = 0; Q4D_CK(cudaDeviceGetLimit(&st, cudaLimitStackSize));
    std::fprintf(stderr, "q4d mem: %s free %zu MiB stack %zu\n", where, fr >> 20, st);
}

// Fixed-window verify timing (Q4D_VERIFY_BENCH=reps): realistic tokens from greedy decoding, same start state,
// each T timed reps times. With nsys (Q4D_NO_PDL=1, graph node trace) this gives a per-kernel breakdown by T.
static void bench_verify(q4d::Decoder& dec, llama_context* ctx, const std::vector<int32_t>& hist, int32_t first, int reps) {
    constexpr int V = q4d::VMAX_DEEP;
    int32_t tokens[V + 1] = {first}, out[V];
    dec.attach(ctx, (int)hist.size(), hist);
    for (int p = 0; p < V; ++p) tokens[p + 1] = dec.step(tokens[p]);
    dec.attach(ctx, (int)hist.size(), hist);
    for (int t = 1; t <= dec.verify_rows(); ++t) dec.verify(tokens, t, out);   // capture
    q4d::deep_union_avg_reset();
    std::vector<float> ms(reps);
    const int only = std::getenv("Q4D_VB_ONLY") ? std::atoi(std::getenv("Q4D_VB_ONLY")) : 0;   // 只测这个 T（配合 ncu --profile-from-start off）
    if (only) Q4D_CK(cudaProfilerStart());
    for (int t = only ? only : 1; t <= (only ? only : dec.verify_rows()); ++t) {
        for (int i = 0; i < reps; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            dec.verify(tokens, t, out);
            ms[i] = std::chrono::duration<float, std::micro>(std::chrono::steady_clock::now() - t0).count();
        }
        std::sort(ms.begin(), ms.end());
        const double u = q4d::deep_union_avg_reset();
        std::printf("verify_bench T %2d median_us %.1f min_us %.1f union %.1f\n", t, ms[reps / 2], ms[0], u);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    const int n_gen = argc > 2 ? std::atoi(argv[2]) : 256;
    int D = argc > 3 ? std::atoi(argv[3]) : 5;   // MTP 最大草稿深度（12-10：5 比 3 智能体复述 / 多轮 +4–5%，代码 +3%；自适应深度逐轮决定实际深度）
    std::string user = argc > 4 ? argv[4] : "Write a calm paragraph about a harbour town at dusk.";
    if (!user.empty() && user[0] == '@') {   // @文件：提示从文件读（长上下文测试）
        FILE* f = std::fopen(user.c_str() + 1, "rb");
        if (!f) { std::fprintf(stderr, "cannot read %s\n", user.c_str() + 1); return 1; }
        std::string s; char buf[65536]; size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
        std::fclose(f);
        user = s;
    }
    const std::string prompt = "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    if (D < 0 || D + 1 > q4d::VMAX_DEEP) { std::fprintf(stderr, "depth must be 0..%d\n", q4d::VMAX_DEEP - 1); return 1; }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999; mp.load_mtp = true;
    // PLE 表放 CUDA pinned 主机内存（GPU 常驻循环要原地读它）；不用 mmap，避免文件页 + 锁页双份占内存
    const bool ple_pinned = !std::getenv("Q4D_NO_GPULOOP");
    static llama_model_tensor_buft_override ov[] = {{"per_layer_token_embd", nullptr}, {nullptr, nullptr}};
    ov[0].buft = ple_pinned ? ggml_backend_cuda_host_buffer_type() : ggml_backend_cpu_buffer_type();
    if (ple_pinned) { mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.lazy_mode = LLAMA_LAZY_MODE_OFF; }   // 整张读进 pinned 缓冲（默认 >4GiB 张量按需 mmap 读）
    mp.tensor_buft_overrides = ov;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    std::vector<llama_token> toks(prompt.size() + 16);
    const int encoded = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), toks.data(), (int) toks.size(), true, true);
    if (encoded <= 0) { std::fprintf(stderr, "prompt tokenization failed (%d)\n", encoded); return 1; }
    toks.resize(encoded);
    // For controlled length sweeps, remove only middle tokens from an oversize
    // concatenated prompt, retaining the chat prefix and the original CTL suffix.
    if (const char* value = std::getenv("Q4D_PROMPT_TOKENS")) {
        const int target = std::atoi(value);
        if (target < 32 || target > encoded) {
            std::fprintf(stderr, "Q4D_PROMPT_TOKENS must be in [32, %d] for this input\n", encoded); return 1;
        }
        toks.erase(toks.begin() + target / 2, toks.end() - (target - target / 2));
    }
    const int N = int(toks.size());
    const int window = std::max(2 * q4d::Decoder::VMAX, D + 1);
    if (n_gen <= 0 || n_gen > 4096 - window || N > q4d::IDX_MAX_CELLS - n_gen - window) {
        std::fprintf(stderr, "prompt %d, generation %d, verify reserve %d (context limit %d, tail limit 4096)\n",
                     N, n_gen, window, q4d::IDX_MAX_CELLS); return 1;
    }
    const int short_limit = q4d::IDX_CLUSTER_POOLS * q4d::KPOOL;
    const bool long_ctx = N + n_gen + window > short_limit;
    const int ctx_limit = long_ctx ? q4d::IDX_MAX_CELLS : short_limit;
    const int tail_budget = long_ctx ? std::clamp(n_gen + q4d::VMAX_DEEP, 2 * q4d::VMAX_DEEP, 4096) : 4096;
    const int max_tail = std::min(tail_budget, ctx_limit - N);
    llama_context_params cp = llama_context_default_params();
    // 分段预填充：每个 token 都要输出（取 MTP 用的 h），一次全输出时 logits 缓冲 = N × 词表 × 4 B（64K 提示约 60 GB）
    const int PCH = std::getenv("Q4D_UBATCH") ? std::max(1024, std::atoi(std::getenv("Q4D_UBATCH"))) : 1024;
    cp.n_ctx = std::clamp(N + n_gen + 512, 4096, q4d::IDX_MAX_CELLS); cp.n_batch = 4096; cp.n_ubatch = 512;
    // Q4D_UBATCH：预填充 ubatch（KV 放主机内存时大 ubatch 摊薄 PCIe 稀疏读取；掩码计算缓冲 ∝ n_ctx × ubatch）
    if (const char* ub = std::getenv("Q4D_UBATCH")) { cp.n_ubatch = std::max(64, std::atoi(ub)); cp.n_batch = std::max<int>(cp.n_batch, cp.n_ubatch); }
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "q4d: failed to initialize llama context\n"); return 1; }
    memdbg("after llama context");
    llama_set_embeddings_nextn(ctx, true, false);
    const int HW = q4d::HC * q4d::N_EMBD;
    // MTP 提示补算：默认在预填充时逐块喂给 Mtp::prefill（只写 KV），不再保存整份 h（每 token 32 KB，1M 时约 32 GB）。
    // Q4D_MTP_PREFILL_OLD=1：旧路径，保存全部 h、之后逐 token 走 mtp.step。
    const bool mtp_old = std::getenv("Q4D_MTP_PREFILL_OLD") != nullptr;
    q4d::ModelW w; q4d::load_model_views(model, w);
    // MTP（KV + 子词表 head）先于 Decoder 分配，深验证的显存检查只需留 SpecLoop 表与 graph 余量
    q4d::Mtp mtp(w, std::clamp(N + n_gen + 64, 8192, ctx_limit));
    std::vector<float> hrows(mtp_old ? (size_t) N * HW : 0);
    std::vector<float> hlast(HW, 0.f);   // h_{N-1}
    // 双缓冲：块 k 的 MTP 补算在后台线程上跑，同时主线程做块 k+1 的 llama_decode
    float* dhc[2] = {nullptr, nullptr}; float* hhc[2] = {nullptr, nullptr};
    if (!mtp_old) for (int k = 0; k < 2; ++k) { Q4D_CK(cudaMalloc(&dhc[k], (size_t) PCH * HW * 4)); Q4D_CK(cudaMallocHost(&hhc[k], (size_t) PCH * HW * 4)); }
    memdbg("before prefill");
    int first = 0;
    const auto tp0 = std::chrono::steady_clock::now();
    double t_mtp_pre = 0;
    std::thread mtp_worker;
    {
        llama_batch b = llama_batch_init(PCH, 0, 1);
        for (int s0 = 0, k = 0; s0 < N; s0 += PCH, k ^= 1) {
            const int nb = std::min(PCH, N - s0);
            for (int i = 0; i < nb; ++i) { b.token[i] = toks[s0 + i]; b.pos[i] = s0 + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
            b.n_tokens = nb;
            if (llama_decode(ctx, b) != 0) { if (mtp_worker.joinable()) mtp_worker.join(); return 1; }
            if (mtp_old) {
                for (int i = 0; i < nb; ++i) { const float* h = llama_get_embeddings_nextn_ith(ctx, i); std::copy(h, h + HW, hrows.begin() + (size_t) (s0 + i) * HW); }
            } else {
                // 位置 s0+i 的输入是 h_{s0+i-1}：第 0 行用上一块最后一行（提示开头为 0）
                if (mtp_worker.joinable()) mtp_worker.join();   // 上一块的 MTP 补算与本块 llama_decode 已重叠；按顺序写 MTP KV
                float* hb = hhc[k];
                std::copy(hlast.begin(), hlast.end(), hb);
                for (int i = 0; i + 1 < nb; ++i) { const float* h = llama_get_embeddings_nextn_ith(ctx, i); std::copy(h, h + HW, hb + (size_t) (i + 1) * HW); }
                { const float* h = llama_get_embeddings_nextn_ith(ctx, nb - 1); std::copy(h, h + HW, hlast.begin()); }
                mtp_worker = std::thread([&, s0, nb, k] {
                    const auto tm = std::chrono::steady_clock::now();
                    Q4D_CK(cudaMemcpy(dhc[k], hhc[k], (size_t) nb * HW * 4, cudaMemcpyHostToDevice));
                    mtp.prefill(toks.data() + s0, dhc[k], nb);
                    t_mtp_pre += std::chrono::duration<double>(std::chrono::steady_clock::now() - tm).count();
                });
            }
            if (s0 + nb == N) {
                const float* lg = llama_get_logits_ith(ctx, nb - 1);
                for (int i = 1; i < q4d::N_VOCAB; ++i) if (lg[i] > lg[first]) first = i;
            }
        }
        llama_batch_free(b);
    }
    if (mtp_worker.joinable()) mtp_worker.join();
    if (mtp_old) std::copy(hrows.end() - HW, hrows.end(), hlast.begin());
    {
        const double tp = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        std::fprintf(stderr, "q4d: prefill %d tokens in %.2f s (%.0f tok/s, MTP prompt KV %.2f s overlapped)\n", N, tp, N / tp, t_mtp_pre);
    }
    for (int k = 0; k < 2; ++k) if (dhc[k]) { cudaFree(dhc[k]); cudaFreeHost(hhc[k]); }
    const std::vector<int32_t> hist(toks.begin(), toks.end());

    const int dl = ple_pinned ? q4d::SpecLoop::lookup_depth(D) : 0;
    const bool verify_check = std::getenv("Q4D_VERIFY_CHECK") != nullptr || std::getenv("Q4D_VERIFY_BENCH") != nullptr;
    if (verify_check && max_tail < 2 * q4d::VMAX_DEEP) return 1;
    if (const char* sv = std::getenv("Q4D_SUBVOCAB"); sv && *sv) {   // 草稿子词表：int32 小端 token id 列表
        std::vector<int32_t> ids;
        if (FILE* f = std::fopen(sv, "rb")) { int32_t v; while (std::fread(&v, 4, 1, f) == 1) ids.push_back(v); std::fclose(f); }
        if (ids.empty()) { std::fprintf(stderr, "cannot read subvocab %s\n", sv); return 1; }
        mtp.set_subvocab(ids);
        std::fprintf(stderr, "draft sub-vocab: %zu tokens\n", ids.size());
    }
    // 深验证（查找草稿 > VMAX-1）多占约 0.6 GiB。长上下文时 KV 已占满显存，先按深验证建 Decoder，
    // 剩余显存不够后面的 SpecLoop 表 + graph 余量时，退回浅验证（SpecLoop 会把查找上限钳到 VMAX-1）。
    memdbg("before decoder");
    std::unique_ptr<q4d::Decoder> decp(new q4d::Decoder(w, max_tail, verify_check ? q4d::VMAX_DEEP : std::max(D, dl) + 1));
    // Include any host-KV cache allocations in the graph headroom check.
    if (!verify_check) decp->attach(ctx, N, hist);
    if (!verify_check && decp->verify_rows() > q4d::Decoder::VMAX) {
        size_t fr = 0, tot = 0; Q4D_CK(cudaMemGetInfo(&fr, &tot));
        size_t reserve = (size_t) 512 << 20;   // SpecLoop graph 实测约 300 MiB
        if (const char* r = std::getenv("Q4D_MEM_RESERVE_MB")) reserve = (size_t) std::atol(r) << 20;
        const size_t need = ggml_nbytes(w.tok_embd) + (size_t) (N + n_gen + 64) * 4 + reserve;
        if (std::getenv("Q4D_MEM_DBG")) std::fprintf(stderr, "q4d: free %zu MiB after deep decoder, need %zu MiB\n", fr >> 20, need >> 20);
        if (fr < need) {
            std::fprintf(stderr, "q4d: free %zu MiB < need %zu MiB after deep-verify decoder; falling back to shallow verify (lookup <= %d)\n",
                         fr >> 20, need >> 20, q4d::Decoder::VMAX - 1);
            decp.reset();
            D = std::min(D, q4d::Decoder::VMAX - 1);   // 浅验证容量内：MTP 深度也钳到 VMAX-1
            decp.reset(new q4d::Decoder(w, max_tail, std::max(D, std::min(dl, q4d::Decoder::VMAX - 1)) + 1));
            decp->attach(ctx, N, hist);
        }
    }
    q4d::Decoder& dec = *decp;
    if (const char* vb = std::getenv("Q4D_VERIFY_BENCH")) { bench_verify(dec, ctx, hist, first, std::max(3, std::atoi(vb))); return 0; }
    if (verify_check) return check_verify(dec, ctx, hist, first) ? 0 : 1;
    auto piece = [&](int t) { char pc[128] = {0}; llama_token_to_piece(vocab, t, pc, 127, 0, true); return std::string(pc); };

    // ---- 参考：普通贪心
    std::vector<int> ref; int x = first;
    memdbg("after attach");
    dec.step(x);
    memdbg("after first step");
    { size_t st = 0; Q4D_CK(cudaDeviceGetLimit(&st, cudaLimitStackSize)); if (st > 1024) std::fprintf(stderr, "q4d: warning: device stack limit grew to %zu B (reserves GBs of VRAM)\n", st); }
    dec.attach(ctx, N, hist);   // 预热（捕获 graph）后重置
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_gen; ++i) { ref.push_back(x); if (llama_vocab_is_eog(vocab, x)) break; x = dec.step(x); }
    const double t_ref = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    memdbg("after ref greedy");
    if (const char* dp = std::getenv("Q4D_DUMP_TOKENS")) {   // 离线回放用：第 1 行提示 token id，第 2 行贪心输出 token id（空格分隔）
        if (FILE* f = std::fopen(dp, "w")) {
            for (int t : toks) std::fprintf(f, "%d ", t);
            std::fprintf(f, "\n");
            for (int t : ref) std::fprintf(f, "%d ", t);
            std::fprintf(f, "\n");
            std::fclose(f);
        }
    }

    // ---- 投机
    dec.attach(ctx, N, hist);
    float* dh; Q4D_CK(cudaMalloc(&dh, (size_t) HW * 4)); Q4D_CK(cudaMemset(dh, 0, (size_t) HW * 4));
    // MTP 提示 KV：新路径在预填充时已写好（后续运行只写 >= N 的位置），这里只回到位置 N；旧路径逐 token 补算
    auto mtp_catchup = [&]() {
        if (mtp_old) {
            mtp.set_pos(0);
            Q4D_CK(cudaMemset(dh, 0, (size_t) HW * 4));
            for (int p = 0; p < N; ++p) {
                if (p > 0) Q4D_CK(cudaMemcpy(dh, hrows.data() + (size_t) (p - 1) * HW, (size_t) HW * 4, cudaMemcpyHostToDevice));
                mtp.step(toks[p], dh, false);
            }
        } else {
            mtp.set_pos(N);
        }
        Q4D_CK(cudaMemcpy(dh, hlast.data(), (size_t) HW * 4, cudaMemcpyHostToDevice));
    };
    mtp_catchup();
    const float* hprev = dh;
    // 预热：各个 T 的 graph 先捕获一次，再重置状态
    { int32_t o[q4d::VMAX_DEEP]; int32_t tt[q4d::VMAX_DEEP]; std::fill_n(tt, q4d::VMAX_DEEP, first); for (int T = 1; T <= D + 1; ++T) dec.verify(tt, T, o); }
    memdbg("after host verify warmup");
    dec.attach(ctx, N, hist);
    std::vector<int> spec; int P = N; x = first; int cycles = 0; long acc_total = 0;
    double t_draft = 0, t_verify = 0, t_catch = 0, t_commit = 0;
    t0 = std::chrono::steady_clock::now();
    while ((int) spec.size() < n_gen) {
        auto ta = std::chrono::steady_clock::now();
        std::vector<int32_t> d(D);
        if (D > 0) {
            mtp.set_pos(P);
            d[0] = mtp.step(x, hprev, true);
            for (int k = 1; k < D; ++k) d[k] = mtp.step(d[k - 1], mtp.r_dev(), true);
        }
        auto tb = std::chrono::steady_clock::now();
        std::vector<int32_t> tt(D + 1); tt[0] = x; for (int k = 0; k < D; ++k) tt[k + 1] = d[k];
        int32_t out[q4d::VMAX_DEEP];
        dec.verify(tt.data(), D + 1, out);
        auto tv = std::chrono::steady_clock::now();
        int a = 0; while (a < D && d[a] == out[a]) ++a;
        dec.commit(a);
        auto tc = std::chrono::steady_clock::now();
        bool eog = false;
        for (int r = 0; r <= a; ++r) { spec.push_back(tt[r]); if (llama_vocab_is_eog(vocab, tt[r])) { eog = true; break; } }
        if (eog) break;
        if (a > 0) {   // MTP 追赶 P+1..P+a（真实 token 与真实 h）
            mtp.set_pos(P + 1);
            for (int i = 1; i <= a; ++i) mtp.step(d[i - 1], dec.hrow_dev(i - 1), false);
        }
        hprev = dec.hrow_dev(a);
        x = out[a]; P += a + 1; ++cycles; acc_total += a;
        auto td = std::chrono::steady_clock::now();
        t_draft += std::chrono::duration<double>(tb - ta).count();
        t_verify += std::chrono::duration<double>(tv - tb).count();
        t_commit += std::chrono::duration<double>(tc - tv).count();
        t_catch += std::chrono::duration<double>(td - tc).count();
        if (llama_vocab_is_eog(vocab, x)) { spec.push_back(x); break; }
    }
    const double t_spec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    size_t same = 0; while (same < ref.size() && same < spec.size() && ref[same] == spec[same]) ++same;
    const size_t n = std::min(ref.size(), spec.size());
    std::string text; for (size_t i = 0; i < spec.size(); ++i) text += piece(spec[i]);
    std::printf("%s\n----\nprompt %d tokens, depth %d\n", text.c_str(), N, D);
    std::printf("reference: %zu tokens in %.3f s -> %.1f tok/s\n", ref.size(), t_ref, ref.size() / t_ref);
    std::printf("spec     : %zu tokens in %.3f s -> %.1f tok/s | cycles %d, accepted/cycle %.2f, tokens/cycle %.2f\n",
                spec.size(), t_spec, spec.size() / t_spec, cycles, cycles ? (double) acc_total / cycles : 0.0,
                cycles ? (double) spec.size() / cycles : 0.0);
    std::printf("per cycle: draft %.3f ms, verify %.3f ms, commit %.3f ms, mtp catch-up %.3f ms\n",
                cycles ? t_draft * 1e3 / cycles : 0.0, cycles ? t_verify * 1e3 / cycles : 0.0,
                cycles ? t_commit * 1e3 / cycles : 0.0, cycles ? t_catch * 1e3 / cycles : 0.0);
    std::printf("identical prefix: %zu / %zu %s\n", same, n, same == n ? "(SPEC == GREEDY)" : "(MISMATCH)");

    memdbg("before gpu loop");
    // ---- GPU 常驻循环（同一起点重来一遍）
    if (D >= 1 && !std::getenv("Q4D_NO_GPULOOP")) {
        auto prep = [&]() {
            dec.attach(ctx, N, hist);
            mtp_catchup();
        };
        std::vector<int32_t> eog;
        for (int t = 0; t < q4d::N_VOCAB; ++t) if (llama_vocab_is_eog(vocab, t)) eog.push_back(t);
        const int batch = std::getenv("Q4D_BATCH") ? std::atoi(std::getenv("Q4D_BATCH")) : 8;
        q4d::SpecLoop loop(dec, mtp, w, D, n_gen, eog);
        prep(); loop.start(hist, first, dh); loop.run(batch);   // 预热（graph 捕获与上传）
            prep(); loop.start(hist, first, dh);
        Q4D_CK(cudaDeviceSynchronize());
        const auto g0 = std::chrono::steady_clock::now();
        const std::vector<int32_t> gout = loop.run(batch);
        const double t_gpu = std::chrono::duration<double>(std::chrono::steady_clock::now() - g0).count();
        memdbg("after gpu loop");
            size_t gs = 0; while (gs < ref.size() && gs < gout.size() && ref[gs] == gout[gs]) ++gs;
        const size_t gn = std::min(ref.size(), gout.size());
        std::printf("gpu loop : %zu tokens in %.3f s -> %.1f tok/s | cycles %d, tokens/cycle %.2f, batch %d\n", gout.size(), t_gpu,
                    gout.size() / t_gpu, loop.cycles(), loop.cycles() ? (double) gout.size() / loop.cycles() : 0.0, batch);
        std::printf("gpu identical prefix: %zu / %zu (ref %zu) %s\n", gs, gn, ref.size(),
                    gs == gn && gout.size() == ref.size() ? "(GPU == GREEDY)" : "(MISMATCH)");
    }
    // ---- 可选：第一步 logits 对比（Q4D_LOGIT_CMP=k：比较第 k 个生成位置，k 之前沿用引擎的贪心 token 走到同一位置）
    if (const char* lc = std::getenv("Q4D_LOGIT_CMP")) {
        const int K = std::atoi(lc) < 1 ? 1 : std::atoi(lc);
        dec.attach(ctx, N, hist);
        std::vector<float> le(q4d::N_VOCAB), ll(q4d::N_VOCAB);
        // 引擎：喂 ref[0..K-1]，取最后一步 logits
        for (int i = 0; i < K && i < (int) ref.size(); ++i) dec.step(ref[i]);
        Q4D_CK(cudaDeviceSynchronize());
        Q4D_CK(cudaMemcpy(le.data(), dec.logits_dev(), q4d::N_VOCAB * 4, cudaMemcpyDeviceToHost));
        llama_batch b2 = llama_batch_init(1, 0, 1);
        for (int i = 0; i < K && i < (int) ref.size(); ++i) {
            b2.n_tokens = 1; b2.token[0] = ref[i]; b2.pos[0] = N + i; b2.n_seq_id[0] = 1; b2.seq_id[0][0] = 0; b2.logits[0] = 1;
            llama_decode(ctx, b2);
        }
        std::copy(llama_get_logits_ith(ctx, 0), llama_get_logits_ith(ctx, 0) + q4d::N_VOCAB, ll.begin());
        llama_memory_seq_rm(llama_get_memory(ctx), 0, N, -1);   // 还原 llama 缓存到提示末尾
        auto top = [&](const std::vector<float>& v) { std::vector<int> id(v.size()); for (size_t i = 0; i < id.size(); ++i) id[i] = (int) i;
            std::partial_sort(id.begin(), id.begin() + 5, id.end(), [&](int a, int b) { return v[a] > v[b]; }); id.resize(5); return id; };
        auto softmax_lp = [&](const std::vector<float>& v) { double m = *std::max_element(v.begin(), v.end()), z = 0; for (float x : v) z += std::exp(x - m); return std::pair<double,double>(m, std::log(z)); };
        const auto [me, ze] = softmax_lp(le); const auto [ml, zl] = softmax_lp(ll);
        double kl = 0, maxd = 0;
        for (int t = 0; t < q4d::N_VOCAB; ++t) {
            const double pl = std::exp(ll[t] - ml - zl), lpe = le[t] - me - ze, lpl = ll[t] - ml - zl;
            kl += pl * (lpl - lpe); maxd = std::max(maxd, (double) std::fabs(le[t] - ll[t]));
        }
        std::printf("logit cmp at gen pos %d: KL(llama||engine) %.3e, max |dlogit| %.4f\n", K, kl, maxd);
        for (int which = 0; which < 2; ++which) {
            const auto& v = which ? ll : le; const double m = which ? ml : me, z = which ? zl : ze;
            std::printf("  %s top5:", which ? "llama " : "engine");
            for (int id : top(v)) std::printf(" [%s] %.4f", piece(id).c_str(), std::exp(v[id] - m - z));
            std::printf("\n");
        }
    }
    // ---- 可选：teacher forcing 一致性扫描（Q4D_KL_SWEEP=n）：沿引擎贪心序列 ref[0..n-1]，两边每步喂同一 token，
    // 统计 KL(llama||engine)、top-1 一致率、引擎 top-1 在 llama 下的概率差。llama 缓存从提示末尾往后写（之后不再用 llama）。
    if (const char* ks = std::getenv("Q4D_KL_SWEEP")) {
        const int K = std::min((int) ref.size(), std::max(1, std::atoi(ks)));
        dec.attach(ctx, N, hist);
        std::vector<float> le(q4d::N_VOCAB);
        llama_batch b3 = llama_batch_init(1, 0, 1);
        std::vector<double> kls; int agree = 0; double gap_sum = 0;
        for (int i = 0; i < K; ++i) {
            dec.step(ref[i]);
            Q4D_CK(cudaDeviceSynchronize());
            Q4D_CK(cudaMemcpy(le.data(), dec.logits_dev(), q4d::N_VOCAB * 4, cudaMemcpyDeviceToHost));
            b3.n_tokens = 1; b3.token[0] = ref[i]; b3.pos[0] = N + i; b3.n_seq_id[0] = 1; b3.seq_id[0][0] = 0; b3.logits[0] = 1;
            if (llama_decode(ctx, b3) != 0) break;
            const float* ll = llama_get_logits_ith(ctx, 0);
            double me = -1e30, ml = -1e30; int ae = 0, al = 0;
            for (int t = 0; t < q4d::N_VOCAB; ++t) { if (le[t] > me) { me = le[t]; ae = t; } if (ll[t] > ml) { ml = ll[t]; al = t; } }
            double ze = 0, zl = 0;
            for (int t = 0; t < q4d::N_VOCAB; ++t) { ze += std::exp(le[t] - me); zl += std::exp(ll[t] - ml); }
            ze = std::log(ze); zl = std::log(zl);
            double kl = 0;
            for (int t = 0; t < q4d::N_VOCAB; ++t) { const double lpl = ll[t] - ml - zl; kl += std::exp(lpl) * (lpl - (le[t] - me - ze)); }
            kls.push_back(kl); agree += ae == al;
            gap_sum += std::exp(ll[al] - ml - zl) - std::exp(ll[ae] - ml - zl);   // 引擎选错时在 llama 分布下损失的概率
        }
        std::vector<double> sk = kls; std::sort(sk.begin(), sk.end());
        double mean = 0; for (double v : kls) mean += v; mean /= kls.empty() ? 1 : kls.size();
        std::printf("kl sweep: N=%d positions %zu | KL mean %.3e median %.3e p90 %.3e | top-1 agree %.1f%% | mean prob gap %.4f\n",
                    N, kls.size(), mean, sk.empty() ? 0 : sk[sk.size() / 2], sk.empty() ? 0 : sk[sk.size() * 9 / 10],
                    100.0 * agree / std::max<size_t>(1, kls.size()), gap_sum / std::max<size_t>(1, kls.size()));
        return 0;
    }
    // ---- 可选：llama.cpp 自己的贪心解码作外部参考（Q4D_LLAMA_REF=1；llama 的缓存此时仍停在提示末尾）
    if (std::getenv("Q4D_LLAMA_REF")) {
        std::vector<int> lref; int y = first;
        llama_batch b1 = llama_batch_init(1, 0, 1);
        for (int i = 0; i < (int) ref.size(); ++i) {
            lref.push_back(y);
            if (llama_vocab_is_eog(vocab, y)) break;
            b1.n_tokens = 1; b1.token[0] = y; b1.pos[0] = N + i; b1.n_seq_id[0] = 1; b1.seq_id[0][0] = 0; b1.logits[0] = 1;
            if (llama_decode(ctx, b1) != 0) { std::fprintf(stderr, "llama decode failed\n"); break; }
            const float* l = llama_get_logits_ith(ctx, 0);
            int best = 0; for (int t = 1; t < q4d::N_VOCAB; ++t) if (l[t] > l[best]) best = t;
            y = best;
        }
        size_t ls = 0; while (ls < ref.size() && ls < lref.size() && ref[ls] == lref[ls]) ++ls;
        std::printf("llama.cpp reference: identical prefix %zu / %zu %s\n", ls, std::min(ref.size(), lref.size()),
                    ls == std::min(ref.size(), lref.size()) ? "(ENGINE == LLAMA)" : "(ENGINE != LLAMA)");
        if (ls < lref.size() && ls < ref.size()) {
            std::string a, c; for (size_t i = ls; i < std::min(ls + 8, ref.size()); ++i) a += piece(ref[i]);
            for (size_t i = ls; i < std::min(ls + 8, lref.size()); ++i) c += piece(lref[i]);
            std::printf("  first diff at %zu: engine [%s] llama [%s]\n", ls, a.c_str(), c.c_str());
        }
    }
    return 0;
}
