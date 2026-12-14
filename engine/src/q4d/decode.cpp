#include "decode.hpp"
#include "gemv.hpp"
#include "kernels.cuh"
#include "qsa_idx.cuh"

#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <chrono>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <typeinfo>
#include <unordered_map>
#include <functional>
#include <vector>
// 只为读 KV 的私有 layers。依赖 llama.cpp 内部头文件的私有成员布局：
// 只在 4f96610ea + engine/patches/*.patch 上编译和测试过（语义最初对照的是 dd6b0fad），换版本需重新核对。
#define private public
#include "llama.h"
#include "llama-context.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-kv-cache.h"
#undef private
#include "ggml.h"

namespace q4d {

namespace {
float* dalloc(size_t n) { float* p; Q4D_CK(cudaMalloc(&p, n * sizeof(float))); Q4D_CK(cudaMemset(p, 0, n * sizeof(float))); return p; }
}

Decoder::Decoder(const ModelW& w, int max_tail, int verify_rows)
    : w_(w), max_tail_(max_tail), verify_rows_(std::max(VMAX, verify_rows)) {
    if (verify_rows_ > VMAX_DEEP) { std::fprintf(stderr, "q4d: verify capacity exceeds %d\n", VMAX_DEEP); std::abort(); }
    const int slots = verify_rows_ > VMAX ? DEEP_SLOTS : RECUR_SLOTS;
    Q4D_CK(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
    for (int il = 0; il < N_LAYER; ++il) {
        if (!is_qsa(il)) {
            d_S_[il] = dalloc(slots * GDN_STATE_SIZE);
            d_cs_[il] = dalloc(slots * GDN_CONV_HISTORY_SIZE);
        } else {
            Q4D_CK(cudaMalloc(&tail_k_[il], (size_t) max_tail * 512 * 2));
            Q4D_CK(cudaMalloc(&tail_v_[il], (size_t) max_tail * 512 * 2));
            Q4D_CK(cudaMalloc(&idx_tail_[il], (size_t) max_tail * 256 * 2));
        }
    }
    d_ple_hist_ = dalloc(slots * PLE_HISTORY_SIZE);
    d_ss_ = dalloc(2 * N_LAYER * 32 + 32);
    d_P_ = dalloc(HC * 512);
    d_kraw_ = dalloc(IDX_DIM); d_qraw_ = dalloc(IDX_HEADS * IDX_DIM); d_qi_ = dalloc(IDX_HEADS * IDX_DIM);
    d_score_ = dalloc(IDX_MAX_POOLS);
    Q4D_CK(cudaMalloc(&d_cells_, (IDX_TOPK + KPOOL) * 4)); Q4D_CK(cudaMalloc(&d_ncells_, 4));
    d_R_ = dalloc(HC * N_EMBD); d_xn_ = dalloc(HC * N_EMBD); d_v_ = dalloc(512); d_lo_ = dalloc(HC_LR);
    d_inj_ = dalloc(HC); d_gate_ = dalloc(HC * N_EMBD); d_mixed_ = dalloc(N_EMBD); d_y_ = dalloc(N_EMBD);
    d_qkvz_ = dalloc(GDN_QKV + GDN_INNER); d_ba_ = dalloc(64); d_c_ = dalloc(GDN_QKV); d_beta_ = dalloc(GDN_HV);
    d_g_ = dalloc(GDN_HV); d_o_ = dalloc(GDN_INNER); d_on_ = dalloc(GDN_INNER);
    d_qg_ = dalloc(2 * N_HEAD * HEAD_DIM); d_k_ = dalloc(512); d_vv_ = dalloc(512); d_qn_ = dalloc(N_HEAD * HEAD_DIM);
    d_agate_ = dalloc(N_HEAD * HEAD_DIM);
    d_rl_ = dalloc(N_EXPERT); d_ge_ = dalloc((TOPK + 1) * FF_EXP); d_ue_ = dalloc((TOPK + 1) * FF_EXP); d_he_ = dalloc((TOPK + 1) * FF_EXP);
    d_ye_ = dalloc((TOPK + 1) * N_EMBD); d_gs_ = dalloc(FF_EXP); d_us_ = dalloc(FF_EXP); d_hs_ = dalloc(FF_EXP);
    d_ys_ = dalloc(N_EMBD); d_shg_ = dalloc(1);
    Q4D_CK(cudaMalloc(&d_ids_, TOPK * 4)); d_rw_ = dalloc(TOPK);
    d_x0_ = dalloc(N_EMBD); d_pemb_ = dalloc(N_EMBD); d_pkey_ = dalloc(HC * N_EMBD); d_pval_ = dalloc(N_EMBD);
    d_logits_ = dalloc(N_VOCAB); d_tv_ = dalloc(256);
    Q4D_CK(cudaMalloc(&d_ti_, 256 * 4)); Q4D_CK(cudaMalloc(&d_tok_, 4));
    Q4D_CK(cudaMalloc(&d_posn_, 3 * sizeof(int32_t)));
    d_hlast_ = dalloc(HC * N_EMBD);
    Q4D_CK(cudaMalloc(&qx_mixed_, (N_EMBD / 32) * sizeof(Q8_1Block)));
    Q4D_CK(cudaMalloc(&qx_on_, (GDN_INNER / 32) * sizeof(Q8_1Block)));
    Q4D_CK(cudaMalloc(&qx_o_, (N_HEAD * HEAD_DIM / 32) * sizeof(Q8_1Block)));
    Q4D_CK(cudaMalloc(&qx_he_, ((TOPK + 1) * FF_EXP / 32) * sizeof(Q8_1Block)));
    build_batches();
    alloc_verify();
    Q4D_CK(cudaMallocHost(&h_x0_, N_EMBD * 4)); Q4D_CK(cudaMallocHost(&h_pemb_, N_EMBD * 4)); Q4D_CK(cudaMallocHost(&h_tok_, 4));
}

void Decoder::make_batch(Batch& b, std::vector<GemvArgs> jobs) {
    b.h = std::move(jobs);
    b.max_rows = 0;
    for (auto& j : b.h) b.max_rows = std::max(b.max_rows, gemv_blocks(j));   // 这里存的是块数
    for (auto& j : b.h) if (j.xmode != XM_PLAIN) b.smem = std::max(b.smem, j.w.in);
    Q4D_CK(cudaMalloc(&b.d, b.h.size() * sizeof(GemvArgs)));
    Q4D_CK(cudaMemcpy(b.d, b.h.data(), b.h.size() * sizeof(GemvArgs), cudaMemcpyHostToDevice));
}

void Decoder::run(const Batch& b) {
    if (gemv_emulate_q8()) { for (auto& j : b.h) gemv(j, st_); return; }
    gemv_batch(b.d, (int) b.h.size(), b.max_rows, st_, b.smem);
}

void Decoder::make_batch2(Batch2& b, std::vector<Gemv2Args> jobs) {
    int acc = 0;
    for (auto& j : jobs) { j.block0 = acc; acc += gemv2_blocks(j); }
    b.total = acc; b.h = std::move(jobs);
    b.plan = make_expert_gemv_plan(b.h.data(), (int) b.h.size());
    Q4D_CK(cudaMalloc(&b.d, b.h.size() * sizeof(Gemv2Args)));
    Q4D_CK(cudaMemcpy(b.d, b.h.data(), b.h.size() * sizeof(Gemv2Args), cudaMemcpyHostToDevice));
}

void Decoder::run2(const Batch2& b, int tokens, const DeepExpertTasks* tasks) { gemv2_expert_batch(b.plan, b.d, (int) b.h.size(), b.total, tokens, st_, tasks); }

void Decoder::build_batches() {
    auto J2 = [](const WView& w, const float* x, const Q8_1Block* qx, float* y) {
        Gemv2Args g; g.a.w = w; g.a.x = x; g.a.y = y; g.qx = qx; return g;
    };
    for (int il = 0; il < N_LAYER; ++il) {
        const LayerW& L = w_.L[il];
        if (!is_qsa(il)) make_batch2(b2_attn_[il], {J2(L.qkv_gate, d_mixed_, qx_mixed_, d_qkvz_), J2(L.beta_alpha, d_mixed_, qx_mixed_, d_ba_)});
        else make_batch2(b2_attn_[il], {J2(L.attn_q, d_mixed_, qx_mixed_, d_qg_), J2(L.attn_k, d_mixed_, qx_mixed_, d_k_),
                                        J2(L.attn_v, d_mixed_, qx_mixed_, d_vv_), J2(L.idx_k, d_mixed_, qx_mixed_, d_kraw_),
                                        J2(L.idx_q, d_mixed_, qx_mixed_, d_qraw_)});
        std::vector<Gemv2Args> gu;
        for (int k = 0; k < TOPK; ++k) {
            Gemv2Args g = J2(L.gate_exps, d_mixed_, qx_mixed_, d_ge_ + k * FF_EXP); g.a.mat_ids = d_ids_; g.a.mat_slot = k; gu.push_back(g);
            Gemv2Args u = J2(L.up_exps, d_mixed_, qx_mixed_, d_ue_ + k * FF_EXP); u.a.mat_ids = d_ids_; u.a.mat_slot = k; gu.push_back(u);
        }
        gu.push_back(J2(L.gate_sh, d_mixed_, qx_mixed_, d_ge_ + TOPK * FF_EXP));
        gu.push_back(J2(L.up_sh, d_mixed_, qx_mixed_, d_ue_ + TOPK * FF_EXP));
        gu.push_back(J2(L.gate_inp_sh, d_mixed_, qx_mixed_, d_shg_));
        make_batch2(b2_gu_[il], gu);
        expert_plan_set_router(b2_gu_[il].plan, d_rl_, d_ids_, d_rw_);
        std::vector<Gemv2Args> dn;
        for (int k = 0; k < TOPK; ++k) {
            Gemv2Args a = J2(L.down_exps, d_he_ + k * FF_EXP, qx_he_ + k * (FF_EXP / 32), d_ye_ + k * N_EMBD);
            a.a.mat_ids = d_ids_; a.a.mat_slot = k; a.a.y_scale = d_rw_; a.a.y_scale_idx = k;
            if (moe_fuse_enabled()) { a.sg = d_ge_ + k * FF_EXP; a.su = d_ue_ + k * FF_EXP; }
            dn.push_back(a);
        }
        {
            Gemv2Args sh = J2(L.down_sh, d_he_ + TOPK * FF_EXP, qx_he_ + TOPK * (FF_EXP / 32), d_ye_ + TOPK * N_EMBD);
            if (moe_fuse_enabled()) { sh.sg = d_ge_ + TOPK * FF_EXP; sh.su = d_ue_ + TOPK * FF_EXP; }
            dn.push_back(sh);
        }
        make_batch2(b2_down_[il], dn);
        j2_out_[il] = is_qsa(il) ? J2(L.attn_out, d_o_, qx_o_, d_y_) : J2(L.ssm_out, d_on_, qx_on_, d_y_);
    }
    j2_head_ = J2(w_.output, d_mixed_, qx_mixed_, d_logits_);

    auto J = [](const WView& w, const float* x, float* y) { GemvArgs a; a.w = w; a.x = x; a.y = y; return a; };
    for (int il = 0; il < N_LAYER; ++il) {
        const LayerW& L = w_.L[il];
        if (!is_qsa(il)) make_batch(b_attn_[il], {J(L.qkv_gate, d_mixed_, d_qkvz_), J(L.beta_alpha, d_mixed_, d_ba_)});
        else make_batch(b_attn_[il], {J(L.attn_q, d_mixed_, d_qg_), J(L.attn_k, d_mixed_, d_k_), J(L.attn_v, d_mixed_, d_vv_),
                                      J(L.idx_k, d_mixed_, d_kraw_), J(L.idx_q, d_mixed_, d_qraw_)});
        std::vector<GemvArgs> gu;
        for (int k = 0; k < TOPK; ++k) {
            GemvArgs g = J(L.gate_exps, d_mixed_, d_ge_ + k * FF_EXP); g.mat_ids = d_ids_; g.mat_slot = k; gu.push_back(g);
            GemvArgs u = J(L.up_exps, d_mixed_, d_ue_ + k * FF_EXP); u.mat_ids = d_ids_; u.mat_slot = k; gu.push_back(u);
        }
        gu.push_back(J(L.gate_sh, d_mixed_, d_ge_ + TOPK * FF_EXP));
        gu.push_back(J(L.up_sh, d_mixed_, d_ue_ + TOPK * FF_EXP));
        gu.push_back(J(L.gate_inp_sh, d_mixed_, d_shg_));
        make_batch(b_ffn_gu_[il], gu);
        std::vector<GemvArgs> dn;
        for (int k = 0; k < TOPK; ++k) {
            GemvArgs a = J(L.down_exps, d_he_ + k * FF_EXP, d_ye_ + k * N_EMBD);
            a.mat_ids = d_ids_; a.mat_slot = k; a.y_scale = d_rw_; a.y_scale_idx = k; dn.push_back(a);
        }
        dn.push_back(J(L.down_sh, d_he_ + TOPK * FF_EXP, d_ye_ + TOPK * N_EMBD));
        make_batch(b_ffn_down_[il], dn);
    }
}

Decoder::~Decoder() {
    report_kv_stats();
    for (auto g : gexec_) if (g) cudaGraphExecDestroy(g);
    for (auto g : vgraph_) if (g) cudaGraphExecDestroy(g);
    for (int il = 0; il < N_LAYER; ++il) {
        if (is_qsa(il)) { free_kv_cache(kv_cache_[il]); continue; }
        cudaFree(d_S_[il]);
        cudaFree(d_cs_[il]);
    }
    for (void* p : verify_allocations_) cudaFree(p);
    cudaFreeHost(h_vx0_); cudaFreeHost(h_vpemb_); cudaFreeHost(h_vtok_);
    cudaFree(d_ple_hist_);
    cudaFree(d_posn_);
    cudaStreamDestroy(st_);
}

void Decoder::report_kv_stats() {
    if (!kv_stats_) return;
    unsigned long long misses = 0, bypasses = 0, steps = 0;
    int layers = 0;
    KvCacheState states[N_LAYER];
    for (const auto& c : kv_cache_) {
        if (!c.slots) continue;
        Q4D_CK(cudaMemcpyAsync(&states[layers++], c.state, sizeof(KvCacheState), cudaMemcpyDeviceToHost, st_));
    }
    if (!layers) return;
    Q4D_CK(cudaStreamSynchronize(st_));
    for (int i = 0; i < layers; ++i) {
        const auto& state = states[i];
        steps = state.step;
        misses += state.total_misses;
        bypasses += state.bypasses;
    }
    if (steps) std::fprintf(stderr, "q4d KV cache: %llu forwards since attach, %d layers, "
                            "%.2f miss pools/forward (all layers), %llu bypassed layer-forwards\n",
                            steps, layers, double(misses) / steps, bypasses);
}

void Decoder::set_base_quantum(int q) {
    if (q < 0 || q % KPOOL || (q && q > max_tail_)) { std::fprintf(stderr, "q4d: bad base quantum %d (tail %d)\n", q, max_tail_); std::abort(); }
    base_quantum_ = q;
}

void Decoder::attach(llama_context* ctx, int n_past, const std::vector<int32_t>& hist, bool cache_base) {
    report_kv_stats();
    const int n_base = base_quantum_ ? n_past / base_quantum_ * base_quantum_ : n_past;
    const int n_copy = n_past - n_base;   // 这些提示 token 的行拷进 tail
    if (n_copy > max_tail_) { std::fprintf(stderr, "q4d: tail full\n"); std::abort(); }
    const char* size_env = std::getenv("Q4D_KV_CACHE_POOLS");
    const int slots = cache_base ? (size_env ? std::atoi(size_env) : 8192) : 0;
    const char* stats_env = std::getenv("Q4D_KV_CACHE_STATS");
    const bool old_stats = kv_stats_;
    kv_stats_ = stats_env && std::atoi(stats_env);
    llama_synchronize(ctx);
    auto* hyb = dynamic_cast<llama_memory_hybrid*>(ctx->get_memory());
    if (!hyb) { std::fprintf(stderr, "q4d: memory is not hybrid\n"); std::abort(); }
    llama_memory_recurrent* rec = hyb->get_mem_recr();
    llama_kv_cache* kv = hyb->get_mem_attn();
    bool verify_cache_changed = n_base_ != n_base || old_stats != kv_stats_;
    for (int il = 0; il < N_LAYER; ++il) {
        if (!is_qsa(il)) {
            Q4D_CK(cudaMemcpy(d_S_[il], rec->s_l[il]->data, GDN_STATE_SIZE * sizeof(float), cudaMemcpyDeviceToDevice));
            Q4D_CK(cudaMemcpy(d_cs_[il], rec->r_l[il]->data, GDN_CONV_HISTORY_SIZE * sizeof(float), cudaMemcpyDeviceToDevice));
        } else {
            const auto* old_k = kv_k_[il];
            const auto* old_v = kv_v_[il];
            const auto* old_idx = idx_base_[il];
            kv_k_[il] = kv_v_[il] = nullptr;
            for (auto& L : kv->layers)
                if ((int) L.il == il) { kv_k_[il] = (const uint16_t*) L.k->data; kv_v_[il] = (const uint16_t*) L.v->data; }
            if (!kv_k_[il]) { std::fprintf(stderr, "q4d: no KV for layer %d\n", il); std::abort(); }
            const uint16_t *src_k = kv_k_[il], *src_v = kv_v_[il];
            verify_cache_changed |= reset_kv_cache(kv_cache_[il], slots, n_base, kv_k_[il], kv_v_[il], st_);
            if (n_copy > 0) {
                Q4D_CK(cudaMemcpyAsync(tail_k_[il], src_k + (size_t) n_base * 512, (size_t) n_copy * 512 * 2, cudaMemcpyDefault, st_));
                Q4D_CK(cudaMemcpyAsync(tail_v_[il], src_v + (size_t) n_base * 512, (size_t) n_copy * 512 * 2, cudaMemcpyDefault, st_));
            }
            idx_base_[il] = nullptr;
            auto* hidx = dynamic_cast<llama_memory_hybrid_idx*>(hyb);
            llama_kv_cache* mi = hidx ? hidx->get_mem_idx() : nullptr;
            if (mi) for (auto& L : mi->layers)
                if ((int) L.il == il) {
                    if (L.k->type != GGML_TYPE_F16 || L.k->ne[0] != 256) {
                        std::fprintf(stderr, "q4d: unexpected indexer cache layout (type %d, ne0 %lld)\n", (int) L.k->type, (long long) L.k->ne[0]);
                        std::abort();
                    }
                    idx_base_[il] = (const uint16_t*) L.k->data;
                }
            if (!idx_base_[il]) { std::fprintf(stderr, "q4d: no indexer cache for layer %d\n", il); std::abort(); }
            if (n_copy > 0)
                Q4D_CK(cudaMemcpyAsync(idx_tail_[il], idx_base_[il] + (size_t) n_base * 256, (size_t) n_copy * 256 * 2, cudaMemcpyDefault, st_));
            verify_cache_changed |= old_k != kv_k_[il] || old_v != kv_v_[il] || old_idx != idx_base_[il];
        }
    }
    Q4D_CK(cudaMemcpy(d_ple_hist_, rec->p_l[1]->data, PLE_HISTORY_SIZE * sizeof(float), cudaMemcpyDeviceToDevice));
    {   // 池化键紧凑副本（llama 的索引器缓存在主机内存时默认开；Q4D_IDX_COMPACT=1 强制 / 0 关）
        static const int mode = [] { const char* e = std::getenv("Q4D_IDX_COMPACT"); return e ? std::atoi(e) : -1; }();
        bool on = mode == 1;
        if (mode < 0) {
            cudaPointerAttributes a{};
            if (cudaPointerGetAttributes(&a, idx_base_[3]) == cudaSuccess) on = a.type == cudaMemoryTypeHost; else cudaGetLastError();
        }
        const int npb = on ? n_base / KPOOL : 0;
        bool realloc = false;
        if (npb > pool_cap_) {
            for (auto& p : pool_c_) { cudaFree(p); p = nullptr; }
            for (int il = 0; il < N_LAYER; ++il) if (is_qsa(il)) Q4D_CK(cudaMalloc(&pool_c_[il], (size_t) npb * IDX_DIM * sizeof(uint16_t)));
            pool_cap_ = npb; realloc = true;
            std::fprintf(stderr, "q4d: compact pooled indexer keys: %d pools/layer (%.0f MiB)\n", npb, (double) npb * IDX_DIM * 2 * (N_LAYER / 4) / (1 << 20));
        }
        for (int il = 0; il < N_LAYER; ++il) if (is_qsa(il) && npb > 0) idx_compact_pooled(idx_base_[il], npb, pool_c_[il], st_);
        Q4D_CK(cudaStreamSynchronize(st_));
        verify_cache_changed |= realloc || npb != npb_;
        npb_ = npb;
    }
    n_base_ = n_base; n_tail_ = n_copy; hist_ = hist;
    recur_slot_ = 0;
    vT_ = 0;
    if ((n_base_ + max_tail_) / KPOOL > IDX_MAX_POOLS) { std::fprintf(stderr, "q4d: indexer supports <= %d cells (n_past %d + tail %d)\n", IDX_MAX_POOLS * KPOOL, n_base_, max_tail_); std::abort(); }
    const int32_t pn[3] = {n_past, n_copy, recur_slot_};
    Q4D_CK(cudaMemcpy(d_posn_, pn, sizeof pn, cudaMemcpyHostToDevice));
    for (auto& g : gexec_) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    if (verify_cache_changed) {
        ++base_generation_;
        for (auto& g : vgraph_) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    }
}

void Decoder::emit(const std::string& name, const float* d, int n) {
    if (on_tensor) { Q4D_CK(cudaStreamSynchronize(st_)); on_tensor(name, d, n); }
}

void Decoder::attend(int il, const float* qn, int* cells, const int* counts, const float* gate,
                     float* out, float* pregate, Q8_1Block* quant, int rows) {
    const auto& c = kv_cache_[il];
    const uint16_t *k = kv_k_[il], *v = kv_v_[il];
    if (c.slots) {
        prepare_kv_cache(c, k, v, n_base_, cells, counts, rows, kv_stats_, st_);
        if (c.may_overflow(rows)) {
            qsa_attn_indirect(qn, &c.state->read_k, &c.state->read_v, n_base_, tail_k_[il], tail_v_[il],
                              cells, counts, gate, out, st_, pregate, quant, rows);
            return;
        }
        k = c.k;
        v = c.v;
    }
    qsa_attn(qn, k, v, n_base_, tail_k_[il], tail_v_[il], cells, counts, gate, out, st_, pregate, quant, rows);
}

void Decoder::host_embed(int32_t token, std::vector<float>& x0, std::vector<float>& pe) {
    x0.resize(N_EMBD);
    cpu_row_to_float(w_.tok_embd, token, x0.data());
    // PLE：当前 token + 前 2 个（遇 EOS 截断，缺失视为 EOS）
    int64_t c[3]; c[0] = token; bool cut = false;
    for (int s = 1; s < 3; ++s) {
        const int64_t idx = (int64_t) hist_.size() - s;
        const int32_t t = cut || idx < 0 ? -1 : hist_[idx];
        cut = cut || t < 0 || t == w_.ple_eos;
        c[s] = cut ? w_.ple_eos : t;
    }
    pe.assign(N_EMBD, 0.f);
    const int per = 8;
    for (int n = 2; n <= 3; ++n) {
        uint64_t mixed = (uint64_t) c[0] * w_.ple_mult[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t) c[j] * w_.ple_mult[j];
        for (int g = 0; g < per; ++g) {
            const int h = (n - 2) * per + g;
            const int64_t row = (int64_t) (mixed % w_.ple_vocab[h] + w_.ple_offset[h]);
            cpu_row_to_float(w_.ple_table, row, pe.data() + h * 128);
        }
    }
    if (w_.ple_scale != 1.f) for (auto& v : pe) v *= w_.ple_scale;
}

void Decoder::hc_mix(const HcW& hw, bool head, int slot, int il) {
    GemvArgs a; a.w = head ? hw.down : hw.down_inject; a.x = d_xn_; a.x3 = ss(slot); a.xmode = XM_HCNORM;
    a.y = d_v_;
    if (gemv_emulate_q8()) {   // 调试仿真路径：整行 GEMV
        gemv(a, st_);
        hc_lo(d_v_, HC_LR, d_lo_, nullptr, st_);
        GemvArgs b; b.w = hw.up; b.x = d_lo_; b.y = d_gate_; gemv(b, st_);
        hc_mix_out_ss(d_xn_, ss(slot), d_gate_, d_mixed_, st_);
    } else {
        static const bool fuse = std::getenv("Q4D_HC_FUSE") != nullptr;   // P3c 原型
        if (fuse) hc_split_upmix(a.w, hw.up, d_xn_, ss(slot), d_P_, d_mixed_, d_v_, st_, qx_mixed_);
        else {
            gemv_hc_split(a, d_P_, st_);
            hc_up_mix(hw.up, d_P_, a.w.out, ss(slot), d_xn_, d_mixed_, d_v_, st_, qx_mixed_);
        }
    }
    if (!head) emit("hc_mixed-" + std::to_string(il), d_mixed_, N_EMBD);
}

void Decoder::layer(int il) {
    const LayerW& L = w_.L[il];
    const std::string sfx = "-" + std::to_string(il);
    const bool fused = gdn_fused_enabled();
    if (on_inject && il > 0) {
        Q4D_CK(cudaStreamSynchronize(st_));
        if (on_inject("l_last-" + std::to_string(il - 1), d_R_, HC * N_EMBD)) hc_ss(d_R_, ss(2 * il), L.hc_attn.norm, d_xn_, st_);
    }
    if (il == 1) {
        GemvArgs a; a.w = L.ple_key; a.x = d_pemb_; a.y = d_pkey_; gemv(a, st_);
        GemvArgs b; b.w = L.ple_value; b.x = d_pemb_; b.y = d_pval_; gemv(b, st_);
        float* hist = d_ple_hist_ + (fused ? 0 : recur_slot_ * PLE_HISTORY_SIZE);
        ple_apply(d_R_, d_pkey_, d_pval_, L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv,
                  L.ple_conv1d, hist, st_, ss(2 * il), L.hc_attn.norm, d_xn_, fused ? recur_slot_dev() : nullptr);
    }
    hc_mix(L.hc_attn, false, 2 * il, il);
    if (!is_qsa(il)) {
        if (gemv_emulate_q8()) run(b_attn_[il]);
        else run2(b2_attn_[il]);
        auto* qon = gemv_emulate_q8() ? nullptr : qx_on_;
        if (fused) {
            gdn_fused(d_S_[il], d_cs_[il], d_qkvz_, L.ssm_conv1d, d_ba_, L.ssm_dt, L.ssm_a, L.ssm_norm,
                      on_tensor ? d_o_ : nullptr, d_on_, qon, recur_slot_dev(), 1, st_);
            emit("attn_output" + sfx, d_o_, GDN_INNER);
        } else {
            float* cs = d_cs_[il] + recur_slot_ * GDN_CONV_HISTORY_SIZE;
            float* S = d_S_[il] + recur_slot_ * GDN_STATE_SIZE;
            gdn_pre(d_qkvz_, cs, L.ssm_conv1d, d_c_, d_ba_, L.ssm_dt, L.ssm_a, d_beta_, d_g_, st_);
            gdn_recur(S, d_c_, d_beta_, d_g_, d_o_, st_);
            emit("attn_output" + sfx, d_o_, GDN_INNER);
            gdn_out_norm(d_o_, d_qkvz_ + GDN_QKV, L.ssm_norm, d_on_, st_, qon);
        }
        if (gemv_emulate_q8()) { GemvArgs c; c.w = L.ssm_out; c.x = d_on_; c.y = d_y_; gemv(c, st_); }
        else gemv2(j2_out_[il], 1, st_);
        emit("linear_attn_out" + sfx, d_y_, N_EMBD);
    } else {
        if (gemv_emulate_q8()) run(b_attn_[il]);
        else run2(b2_attn_[il]);
        idx_prep(d_kraw_, d_qraw_, L.idx_q_norm, L.idx_k_norm, d_posn_, idx_base_[il], n_base_, idx_tail_[il], d_qi_, st_);
        idx_score(d_qi_, d_posn_, idx_base_[il], n_base_, idx_tail_[il], (n_base_ + max_tail_) / KPOOL, d_score_, st_, 1, pool_c_[il], npb_);
        idx_select(d_score_, d_posn_, d_cells_, d_ncells_, st_, 1, (n_base_ + max_tail_) / KPOOL);
        static FILE* dumpf = [] { const char* e = std::getenv("Q4D_DUMP_SEL"); return e ? std::fopen(e, "wb") : nullptr; }();
        if (dumpf) {
            // 长上下文测量：逐步逐 QSA 层记录选中的 cell（需 Q4D_NO_GRAPH=1 走即时模式）。记录 = int32 [n_base+n_tail, il, n, cells...]
            Q4D_CK(cudaStreamSynchronize(st_));
            int32_t n = 0; Q4D_CK(cudaMemcpy(&n, d_ncells_, 4, cudaMemcpyDeviceToHost));
            std::vector<int32_t> rec(3 + n); rec[0] = n_base_ + n_tail_; rec[1] = il; rec[2] = n;
            Q4D_CK(cudaMemcpy(rec.data() + 3, d_cells_, (size_t) n * 4, cudaMemcpyDeviceToHost));
            std::fwrite(rec.data(), 4, rec.size(), dumpf); std::fflush(dumpf);
        }
        qsa_prep(d_qg_, d_k_, d_vv_, L.q_norm, L.k_norm, d_posn_, d_qn_, d_agate_, tail_k_[il], tail_v_[il], st_,
                 on_tensor ? d_on_ : nullptr);
        emit("Qcur" + sfx, d_qn_, N_HEAD * HEAD_DIM);
        emit("Kcur" + sfx, d_on_, N_HEAD_KV * HEAD_DIM);
        emit("Vcur" + sfx, d_vv_, N_HEAD_KV * HEAD_DIM);
        attend(il, d_qn_, d_cells_, d_ncells_, d_agate_, d_o_,
               on_tensor ? d_on_ : nullptr, gemv_emulate_q8() ? nullptr : qx_o_, 1);
        emit("kqv_out" + sfx, d_on_, N_HEAD * HEAD_DIM);
        if (gemv_emulate_q8()) { GemvArgs d; d.w = L.attn_out; d.x = d_o_; d.y = d_y_; gemv(d, st_); }
        else gemv2(j2_out_[il], 1, st_);
        emit("attn_output" + sfx, d_y_, N_EMBD);
    }
    hc_combine_ss(d_R_, d_y_, nullptr, nullptr, d_v_, ss(2 * il + 1), L.hc_ffn.norm, d_xn_, st_);
    emit("hc_combine" + sfx, d_R_, HC * N_EMBD);
    if (on_inject) {
        Q4D_CK(cudaStreamSynchronize(st_));
        if (on_inject("hc_combine" + sfx, d_R_, HC * N_EMBD)) hc_ss(d_R_, ss(2 * il + 1), L.hc_ffn.norm, d_xn_, st_);
    }
    hc_mix(L.hc_ffn, false, 2 * il + 1, il);
    // MoE
    // 融合时路由在 gate/up 专家 kernel 里做（调试 / 仿真路径仍单独跑）。T=1 默认用门控路由 v2（P3a）；Q4D_GATE_OLD=1 回到 gemv + router_top8
    if (!b2_gu_[il].plan.rl || on_tensor || gemv_emulate_q8()) {
        static const bool gate_old = std::getenv("Q4D_GATE_OLD") != nullptr;   // P3a：T=1 也用门控路由 v2（与 gemv + router_top8 逐位相同）
        if (!gate_old || std::getenv("Q4D_GATE_ROUTER_T1"))
            gate_router(L.gate_inp, d_mixed_, 0, d_rl_, d_ids_, d_rw_, 1, 1, TOPK, nullptr, nullptr, nullptr, st_);
        else {
            { GemvArgs a; a.w = L.gate_inp; a.x = d_mixed_; a.y = d_rl_; gemv(a, st_); }
            router_top8(d_rl_, d_ids_, d_rw_, st_);
        }
    } else { GemvArgs a; a.w = L.gate_inp; a.x = d_mixed_; a.y = d_rl_; gemv(a, st_); }
    if (on_tensor) {
        Q4D_CK(cudaStreamSynchronize(st_));
        int32_t ids[TOPK]; Q4D_CK(cudaMemcpy(ids, d_ids_, sizeof ids, cudaMemcpyDeviceToHost));
        float f[TOPK]; for (int k = 0; k < TOPK; ++k) f[k] = (float) ids[k];
        float* tmp; Q4D_CK(cudaMalloc(&tmp, sizeof f)); Q4D_CK(cudaMemcpy(tmp, f, sizeof f, cudaMemcpyHostToDevice));
        emit("ffn_moe_topk" + sfx, tmp, TOPK); cudaFree(tmp);
        emit("ffn_moe_logits" + sfx, d_rl_, N_EXPERT);
    }
    if (gemv_emulate_q8()) {
        run(b_ffn_gu_[il]);
        swiglu(d_ge_, d_ue_, d_he_, (TOPK + 1) * FF_EXP, st_);
        run(b_ffn_down_[il]);
    } else {
        run2(b2_gu_[il]);
        if (std::getenv("Q4D_DBG_EXPERT_TWICE")) run2(b2_gu_[il]);   // 调试：L2 命中上限
        if (!b2_down_[il].plan.fuse_swiglu) swiglu(d_ge_, d_ue_, d_he_, (TOPK + 1) * FF_EXP, st_, qx_he_);   // 融合时在 down kernel 里做
        run2(b2_down_[il]);
        if (std::getenv("Q4D_DBG_EXPERT_TWICE")) run2(b2_down_[il]);
    }
    if (on_tensor) moe_combine(d_ye_, d_ye_ + TOPK * N_EMBD, d_shg_, d_y_, st_);   // 仅调试时物化 ffn_out
    emit("ffn_out" + sfx, d_y_, N_EMBD);
    hc_combine_ss(d_R_, nullptr, d_ye_, d_shg_, d_v_, ss(2 * il + 2),
                  il + 1 < N_LAYER ? w_.L[il + 1].hc_attn.norm : w_.hc_head.norm, d_xn_, st_);
    emit("l_last" + sfx, d_R_, HC * N_EMBD);
}

void Decoder::forward() {
    Q4D_CK(cudaMemcpyAsync(d_x0_, h_x0_, N_EMBD * 4, cudaMemcpyHostToDevice, st_));
    Q4D_CK(cudaMemcpyAsync(d_pemb_, h_pemb_, N_EMBD * 4, cudaMemcpyHostToDevice, st_));
    emit("ple_embd", d_pemb_, N_EMBD);
    hc_init_ss(d_R_, d_x0_, ss(0), w_.L[0].hc_attn.norm, d_xn_, st_);
    for (int il = 0; il < N_LAYER; ++il) layer(il);
    emit("h_nextn", d_R_, HC * N_EMBD);
    Q4D_CK(cudaMemcpyAsync(d_hlast_, d_R_, HC * N_EMBD * 4, cudaMemcpyDeviceToDevice, st_));
    hc_mix(w_.hc_head, true, 2 * N_LAYER, -1);
    emit("result_norm", d_mixed_, N_EMBD);
    if (gemv_emulate_q8()) { GemvArgs o; o.w = w_.output; o.x = d_mixed_; o.y = d_logits_; gemv(o, st_); }
    else gemv2(j2_head_, 1, st_);
    emit("result_output", d_logits_, N_VOCAB);
    argmax(d_logits_, N_VOCAB, d_tok_, d_tv_, d_ti_, st_);
    Q4D_CK(cudaMemcpyAsync(h_tok_, d_tok_, 4, cudaMemcpyDeviceToHost, st_));
    advance_pos(d_posn_, st_, gdn_fused_enabled());
}

int32_t Decoder::step(int32_t token) {
    if (n_tail_ >= max_tail_) { std::fprintf(stderr, "q4d: tail full\n"); std::abort(); }
    static const bool timing = std::getenv("Q4D_TIMING") != nullptr;
    static double t_host = 0, t_gpu = 0; static int n_t = 0;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> x0, pe;
    host_embed(token, x0, pe);
    std::memcpy(h_x0_, x0.data(), N_EMBD * 4);
    std::memcpy(h_pemb_, pe.data(), N_EMBD * 4);
    const auto t1 = std::chrono::steady_clock::now();
    const bool debug = on_tensor || on_inject || std::getenv("Q4D_NO_GRAPH");
    if (debug) {
        forward();
    } else {
        auto& exec = gexec_[gdn_fused_enabled() ? 0 : recur_slot_];
        if (!exec) {
            cudaGraph_t g;
            Q4D_CK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
            forward();
            Q4D_CK(cudaStreamEndCapture(st_, &g));
            Q4D_CK(cudaGraphInstantiate(&exec, g, 0));
            cudaGraphDestroy(g);
        }
        Q4D_CK(cudaGraphLaunch(exec, st_));
    }
    Q4D_CK(cudaStreamSynchronize(st_));
    if (timing) {
        const auto t2 = std::chrono::steady_clock::now();
        t_host += std::chrono::duration<double, std::micro>(t1 - t0).count();
        t_gpu += std::chrono::duration<double, std::micro>(t2 - t1).count();
        if (++n_t % 64 == 0) std::fprintf(stderr, "q4d timing: host_embed %.1f us, gpu %.1f us per token\n", t_host / n_t, t_gpu / n_t);
    }
    hist_.push_back(token);
    ++n_tail_;
    if (gdn_fused_enabled()) recur_slot_ = (recur_slot_ + 1) % RECUR_SLOTS;
    vT_ = 0;
    return *h_tok_;
}

}  // namespace q4d
