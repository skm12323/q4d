#include "mtp.hpp"
#include <cstdlib>
#include "gemv.hpp"
#include "kernels.cuh"
#include "qsa_idx.cuh"
#include "spec_kernels.cuh"
#include "ggml.h"
#include <algorithm>
#include <cstring>
#include <utility>
#include <vector>

namespace q4d {

namespace {
float* dz(size_t n) { float* p; Q4D_CK(cudaMalloc(&p, n * 4)); Q4D_CK(cudaMemset(p, 0, n * 4)); return p; }
constexpr int SR = HC * N_EMBD, SX = 2 * SR, SP = HC * 512, SV = 512;
constexpr int SO = N_HEAD * HEAD_DIM, SK = N_HEAD_KV * HEAD_DIM, SI = IDX_HEADS * IDX_DIM;
}

struct Mtp::MergeBuffers {
    float *e, *X, *R, *xw, *ss, *P, *v, *mixed, *y;
    float *qg, *k, *vv, *kraw, *qraw, *qi, *score, *qn, *agate, *o;
    float *rl, *rw, *shg, *ye;
    float *ge, *ue, *he, *yd, *uw;
    int32_t *cells, *ncells, *ids, *uids, *umap;
    Q8_1Block *qX, *qmix, *qo, *qhe;
    B2 attn;
    Gemv2Args out;
    std::vector<B2> gu, down;
    std::vector<void*> allocations;

    template <class T> T* alloc(size_t n) {
        T* p;
        Q4D_CK(cudaMalloc(&p, n * sizeof(T)));
        allocations.push_back(p);
        return p;
    }
    ~MergeBuffers() {
        for (void* p : allocations) cudaFree(p);
    }
};

namespace {
// P3a：把 MTP 的 HC 矩阵（GGUF 里是 Q5_K）转成 Q8_0，以便走主模型的两段 HC 路径（split / up_mix 只支持 Q8_0）。
// 只影响草稿数值（不受投机 == 贪心约束）；转换在加载时做一次。
WView hc_to_q8_0(const WView& w) {
    if (!w.valid() || w.type == WType::Q8_0 || w.n_mat != 1) return w;
    const auto* tr = ggml_get_type_traits((ggml_type) w.type);
    if (!tr || !tr->to_float) return w;
    const int64_t n = w.in, rows = w.out;
    std::vector<uint8_t> src((size_t) rows * w.row_bytes);
    Q4D_CK(cudaMemcpy(src.data(), w.p, src.size(), cudaMemcpyDeviceToHost));
    std::vector<float> f((size_t) rows * n);
    for (int64_t r = 0; r < rows; ++r) tr->to_float(src.data() + r * w.row_bytes, f.data() + r * n, n);
    const size_t rb = ggml_row_size(GGML_TYPE_Q8_0, n);
    std::vector<uint8_t> dst(rb * rows);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), dst.data(), 0, rows, n, nullptr);
    uint8_t* d; Q4D_CK(cudaMalloc(&d, dst.size()));
    Q4D_CK(cudaMemcpy(d, dst.data(), dst.size(), cudaMemcpyHostToDevice));
    WView o = w; o.p = d; o.type = WType::Q8_0; o.row_bytes = rb; o.mat_bytes = rb * rows;
    return o;
}
}  // namespace

Mtp::Mtp(const ModelW& w, int max_ctx) : w_(w), m_(w.mtp), max_ctx_(max_ctx), max_pools_(max_ctx / KPOOL) {
    if (max_ctx <= 0 || max_ctx > IDX_MAX_CELLS) {
        std::fprintf(stderr, "q4d: MTP context %d outside 1..%d\n", max_ctx, IDX_MAX_CELLS); std::abort();
    }
    if (!m_.loaded) { std::fprintf(stderr, "q4d: MTP tensors not loaded (llama_model_params.load_mtp)\n"); std::abort(); }
    if (!std::getenv("Q4D_MTP_HC_OLD")) {
        for (HcW* h : {&m_.L.hc_attn, &m_.L.hc_ffn}) { h->down_inject = hc_to_q8_0(h->down_inject); h->up = hc_to_q8_0(h->up); }
        m_.head_down = hc_to_q8_0(m_.head_down); m_.head_up = hc_to_q8_0(m_.head_up);
    }
    Q4D_CK(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
    const char* placement = std::getenv("Q4D_MTP_HOST");
    const size_t kv_words = size_t(max_ctx) * SK, idx_words = size_t(max_ctx) * 2 * IDX_DIM;
    if (placement ? std::atoi(placement) != 0 : max_ctx > IDX_CLUSTER_POOLS * KPOOL) {
        Q4D_CK(cudaHostAlloc(&host_cache_, (2 * kv_words + idx_words) * sizeof(uint16_t), cudaHostAllocMapped));
        void* mapped = nullptr;
        Q4D_CK(cudaHostGetDevicePointer(&mapped, host_cache_, 0));
        kv_k_ = static_cast<uint16_t*>(mapped);
        kv_v_ = kv_k_ + kv_words;
        idx_ = kv_v_ + kv_words;
        const char* compact = std::getenv("Q4D_IDX_COMPACT");
        if (max_pools_ && (!compact || std::atoi(compact)))
            Q4D_CK(cudaMalloc(&compact_, size_t(max_pools_) * IDX_DIM * sizeof(uint16_t)));
    } else {
        Q4D_CK(cudaMalloc(&kv_k_, kv_words * sizeof(uint16_t)));
        Q4D_CK(cudaMalloc(&kv_v_, kv_words * sizeof(uint16_t)));
        Q4D_CK(cudaMalloc(&idx_, idx_words * sizeof(uint16_t)));
    }
    Q4D_CK(cudaMalloc(&d_posn_, 8)); set_pos(0);
    Q4D_CK(cudaMallocHost(&h_e_, N_EMBD * 4)); Q4D_CK(cudaMallocHost(&h_tok_, 4));
    d_e_ = dz(N_EMBD); d_h_ = dz(HC * N_EMBD); d_X_ = dz(HC * 2 * N_EMBD); d_R_ = dz(HC * N_EMBD); d_xw_ = dz(HC * N_EMBD);
    d_xn_ = dz(HC * N_EMBD); d_P_ = dz(HC * 512); d_ss_ = dz(3 * 32); d_v_ = dz(512); d_lo_ = dz(HC_LR); d_gate_ = dz(HC * N_EMBD);
    d_mixed_ = dz(N_EMBD); d_y_ = dz(N_EMBD);
    d_qg_ = dz(2 * N_HEAD * HEAD_DIM); d_k_ = dz(512); d_vv_ = dz(512); d_kraw_ = dz(IDX_DIM); d_qraw_ = dz(IDX_HEADS * IDX_DIM);
    d_qi_ = dz(IDX_HEADS * IDX_DIM); d_score_ = dz(idx_score_elements(max_pools_, 1)); d_qn_ = dz(N_HEAD * HEAD_DIM); d_agate_ = dz(N_HEAD * HEAD_DIM);
    d_o_ = dz(N_HEAD * HEAD_DIM);
    d_rl_ = dz(N_EXPERT); d_rw_ = dz(TOPK); d_ge_ = dz((TOPK + 1) * FF_EXP); d_ue_ = dz((TOPK + 1) * FF_EXP);
    d_he_ = dz((TOPK + 1) * FF_EXP); d_ye_ = dz((TOPK + 1) * N_EMBD); d_shg_ = dz(1); d_logits_ = dz(N_VOCAB); d_tv_ = dz(256); d_ts_ = dz(256);
    Q4D_CK(cudaMalloc(&d_ids_, TOPK * 4)); Q4D_CK(cudaMalloc(&d_cells_, (IDX_TOPK + KPOOL) * 4)); Q4D_CK(cudaMalloc(&d_ncells_, 4));
    Q4D_CK(cudaMalloc(&d_ti_, 256 * 4)); Q4D_CK(cudaMalloc(&d_tok_, 4));
    Q4D_CK(cudaMalloc(&q_X_, HC * 2 * N_EMBD / 32 * sizeof(Q8_1Block)));
    Q4D_CK(cudaMalloc(&q_mix_, N_EMBD / 32 * sizeof(Q8_1Block)));
    Q4D_CK(cudaMalloc(&q_o_, N_HEAD * HEAD_DIM / 32 * sizeof(Q8_1Block)));
    Q4D_CK(cudaMalloc(&q_he_, (TOPK + 1) * FF_EXP / 32 * sizeof(Q8_1Block)));
    build_batches();
}

Mtp::B2 Mtp::make_b2(std::vector<Gemv2Args> jobs) {
    B2 b; int acc = 0;
    for (auto& j : jobs) { j.block0 = acc; acc += gemv2_blocks(j); }
    b.n = (int) jobs.size(); b.total = acc;
    b.plan = make_expert_gemv_plan(jobs.data(), b.n);
    Q4D_CK(cudaMalloc(&b.d, jobs.size() * sizeof(Gemv2Args)));
    Q4D_CK(cudaMemcpy(b.d, jobs.data(), jobs.size() * sizeof(Gemv2Args), cudaMemcpyHostToDevice));
    return b;
}
void Mtp::run_b2(const B2& b, int tokens) { gemv2_expert_batch(b.plan, b.d, b.n, b.total, tokens, st_); }

void Mtp::build_batches() {
    const LayerW& L = m_.L;
    auto J = [](const WView& w, const float* x, const Q8_1Block* qx, float* y, size_t ys = 0) {
        Gemv2Args g; g.a.w = w; g.a.x = x; g.a.y = y; g.qx = qx; g.y_stride = ys; return g;
    };
    b_eh_ = make_b2({J(m_.eh_proj, d_X_, q_X_, d_R_, N_EMBD)});   // 4 路 = 4 列
    b_attn_ = make_b2({J(L.attn_q, d_mixed_, q_mix_, d_qg_), J(L.attn_k, d_mixed_, q_mix_, d_k_), J(L.attn_v, d_mixed_, q_mix_, d_vv_),
                       J(L.idx_k, d_mixed_, q_mix_, d_kraw_), J(L.idx_q, d_mixed_, q_mix_, d_qraw_)});
    b_out_ = make_b2({J(L.attn_out, d_o_, q_o_, d_y_)});
    std::vector<Gemv2Args> gu, dn;
    for (int k = 0; k < TOPK; ++k) {
        Gemv2Args g = J(L.gate_exps, d_mixed_, q_mix_, d_ge_ + k * FF_EXP); g.a.mat_ids = d_ids_; g.a.mat_slot = k; gu.push_back(g);
        Gemv2Args u = J(L.up_exps, d_mixed_, q_mix_, d_ue_ + k * FF_EXP); u.a.mat_ids = d_ids_; u.a.mat_slot = k; gu.push_back(u);
        Gemv2Args d = J(L.down_exps, d_he_ + k * FF_EXP, q_he_ + k * (FF_EXP / 32), d_ye_ + k * N_EMBD);
        d.a.mat_ids = d_ids_; d.a.mat_slot = k; d.a.y_scale = d_rw_; d.a.y_scale_idx = k;
        if (moe_fuse_enabled()) { d.sg = d_ge_ + k * FF_EXP; d.su = d_ue_ + k * FF_EXP; }
        dn.push_back(d);
    }
    gu.push_back(J(L.gate_sh, d_mixed_, q_mix_, d_ge_ + TOPK * FF_EXP));
    gu.push_back(J(L.up_sh, d_mixed_, q_mix_, d_ue_ + TOPK * FF_EXP));
    gu.push_back(J(L.gate_inp_sh, d_mixed_, q_mix_, d_shg_));
    {
        Gemv2Args sh = J(L.down_sh, d_he_ + TOPK * FF_EXP, q_he_ + TOPK * (FF_EXP / 32), d_ye_ + TOPK * N_EMBD);
        if (moe_fuse_enabled()) { sh.sg = d_ge_ + TOPK * FF_EXP; sh.su = d_ue_ + TOPK * FF_EXP; }
        dn.push_back(sh);
    }
    b_gu_ = make_b2(gu); b_down_ = make_b2(dn);
    expert_plan_set_router(b_gu_.plan, d_rl_, d_ids_, d_rw_);
    b_head_ = make_b2({J(w_.output, d_mixed_, q_mix_, d_logits_)});
}

void Mtp::alloc_merge() {
    if (merge_) return;
    constexpr int max_rows = RECUR_SLOTS - 1;
    auto& b = *(merge_ = std::make_unique<MergeBuffers>());
    auto f = [&](size_t stride) { return b.alloc<float>(max_rows * stride); };
    auto i = [&](size_t stride) { return b.alloc<int32_t>(max_rows * stride); };
    auto q = [&](size_t stride) { return b.alloc<Q8_1Block>(max_rows * stride / 32); };
    b.e = f(N_EMBD); b.X = f(SX); b.R = f(SR); b.xw = f(SR); b.ss = f(32); b.P = f(SP); b.v = f(SV);
    b.mixed = f(N_EMBD); b.y = f(N_EMBD);
    b.qg = f(2 * SO); b.k = f(SK); b.vv = f(SK); b.kraw = f(IDX_DIM); b.qraw = f(SI);
    b.qi = f(SI); b.score = b.alloc<float>(idx_score_elements(max_pools_, max_rows)); b.qn = f(SO); b.agate = f(SO); b.o = f(SO);
    b.cells = i(IDX_CELL_STRIDE); b.ncells = i(IDX_COUNT_STRIDE);
    b.rl = f(N_EXPERT); b.ids = i(TOPK); b.rw = f(TOPK); b.shg = f(1);
    b.ye = b.alloc<float>((TOPK + max_rows) * N_EMBD); // hc_combine_ss 仍从 ye[TOPK] 取共享专家
    const int umax = max_rows * TOPK;
    b.uids = b.alloc<int32_t>(umax); b.umap = i(TOPK); b.uw = f(umax);
    b.ge = f((umax + 1) * FF_EXP); b.ue = f((umax + 1) * FF_EXP); b.he = f((umax + 1) * FF_EXP);
    // swiglu 也覆盖未使用的并集槽，给首次读取的槽一个初值。
    Q4D_CK(cudaMemset(b.ge, 0, (size_t) max_rows * (umax + 1) * FF_EXP * sizeof(float)));
    Q4D_CK(cudaMemset(b.ue, 0, (size_t) max_rows * (umax + 1) * FF_EXP * sizeof(float)));
    b.yd = f(umax * N_EMBD);
    b.qX = q(SX); b.qmix = q(N_EMBD); b.qo = q(SO); b.qhe = q((umax + 1) * FF_EXP);

    const LayerW& L = m_.L;
    auto job = [](const WView& w, const float* x, const Q8_1Block* qx, float* y, size_t ys) {
        Gemv2Args j; j.a.w = w; j.a.x = x; j.qx = qx; j.a.y = y; j.y_stride = ys; return j;
    };
    auto mix_job = [&](const WView& w, float* y, size_t ys) { return job(w, b.mixed, b.qmix, y, ys); };
    b.attn = make_b2({mix_job(L.attn_q, b.qg, 2 * SO), mix_job(L.attn_k, b.k, SK), mix_job(L.attn_v, b.vv, SK),
                      mix_job(L.idx_k, b.kraw, IDX_DIM), mix_job(L.idx_q, b.qraw, SI)});
    b.allocations.push_back(b.attn.d);
    b.out = job(L.attn_out, b.o, b.qo, b.y, N_EMBD);

    b.gu.resize(max_rows + 1);
    b.down.resize(max_rows + 1);
    for (int rows = 2; rows <= max_rows; ++rows) {
        const int slots = rows * TOPK;
        std::vector<Gemv2Args> gu, down;
        for (int u = 0; u <= slots; ++u) {
            const bool shared = u == slots;
            const size_t off = (size_t) u * rows * FF_EXP;
            auto g = mix_job(shared ? L.gate_sh : L.gate_exps, b.ge + off, FF_EXP);
            auto up = mix_job(shared ? L.up_sh : L.up_exps, b.ue + off, FF_EXP);
            auto d = job(shared ? L.down_sh : L.down_exps, b.he + off, b.qhe + off / 32,
                         shared ? b.ye + TOPK * N_EMBD : b.yd + (size_t) u * rows * N_EMBD, N_EMBD);
            if (!shared) {
                g.a.mat_ids = up.a.mat_ids = d.a.mat_ids = b.uids;
                g.a.mat_slot = up.a.mat_slot = d.a.mat_slot = u;
                g.skip_neg = up.skip_neg = d.skip_neg = 1;
                d.a.y_scale = b.uw + u * rows;
                d.y_scale_stride = 1;
            }
            if (moe_fuse_enabled()) { d.sg = b.ge + off; d.su = b.ue + off; }
            gu.push_back(g); gu.push_back(up); down.push_back(d);
        }
        gu.push_back(mix_job(L.gate_inp_sh, b.shg, 1));
        b.gu[rows] = make_b2(std::move(gu));
        b.down[rows] = make_b2(std::move(down));
        b.allocations.push_back(b.gu[rows].d);
        b.allocations.push_back(b.down[rows].d);
    }
}

void Mtp::set_subvocab(const std::vector<int32_t>& ids) {
    if (g_head_) { std::fprintf(stderr, "q4d: set_subvocab after head graph capture\n"); std::abort(); }
    if (ids.empty()) return;
    const WView& o = w_.output;
    n_head_ = (int) ids.size();
    Q4D_CK(cudaMalloc(&d_subids_, ids.size() * 4));
    Q4D_CK(cudaMemcpy(d_subids_, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    Q4D_CK(cudaMalloc(&d_subw_, ids.size() * o.row_bytes));
    gather_rows(o.p, o.row_bytes, d_subids_, n_head_, d_subw_, st_);
    Q4D_CK(cudaStreamSynchronize(st_));
    WView sub = o; sub.p = d_subw_; sub.out = n_head_;
    Gemv2Args g; g.a.w = sub; g.a.x = d_mixed_; g.a.y = d_logits_; g.qx = q_mix_;
    b_head_ = make_b2({g});
}

Mtp::~Mtp() {
    if (h_pe_) cudaFreeHost(h_pe_);
    if (g_head_) cudaGraphExecDestroy(g_head_);
    if (g_nohead_) cudaGraphExecDestroy(g_nohead_);
    if (host_cache_) cudaFreeHost(host_cache_);
    else { cudaFree(kv_k_); cudaFree(kv_v_); cudaFree(idx_); }
    cudaFree(compact_);
    cudaFree(d_score_);
    cudaStreamDestroy(st_);
}

void Mtp::set_pos(int pos) {
    pos_ = pos;
    const int32_t pn[2] = {pos, pos};   // base 为空：tail 下标 = 位置
    Q4D_CK(cudaMemcpy(d_posn_, pn, sizeof pn, cudaMemcpyHostToDevice));
}

// 通用 HC_MIX：xw/ss 已由上一步写好；head 时用独立的 down（无 inject）
bool Mtp::hc_mix(const HcW& hw, int slot) {
    return hc_mix(hw.down_inject, hw.up, d_xw_, d_ss_ + slot * 32, d_P_, d_v_, d_mixed_, q_mix_, HcRows{});
}

bool Mtp::hc_mix(const WView& dn, const WView& up, const float* xw, const float* ss,
                 float* P, float* v, float* mixed, Q8_1Block* qm, const HcRows& ro) {
    static const bool old = std::getenv("Q4D_MTP_HC_OLD") != nullptr;
    if (!old && dn.type == WType::Q8_0 && up.type == WType::Q8_0) {
        // P3a：与主模型相同的两段路径（split 内按路乘 RMS 缩放 -> up_mix 算 lo/up/混合并直接量化成 q8_1）
        GemvArgs a; a.w = dn; a.x = xw; a.x3 = ss; a.xmode = XM_HCNORM; a.y = v;
        gemv_hc_split(a, P, st_, ro.n, ro.xw, ro.P);
        hc_up_mix(up, P, dn.out, ss, xw, mixed, v, st_, qm, ro);
        return true;
    }
    for (int r = 0; r < ro.n; ++r) {
        const float* xr = xw + r * ro.xw;
        const float* sr = ss + r * ro.ss;
        float* vr = v + r * ro.v;
        hc_xn(xr, sr, d_xn_, st_);
        GemvArgs a; a.w = dn; a.x = d_xn_; a.y = vr; gemv(a, st_);
        hc_lo(vr, HC_LR, d_lo_, nullptr, st_);
        GemvArgs b; b.w = up; b.x = d_lo_; b.y = d_gate_; gemv(b, st_);
        hc_mix_out_ss(xr, sr, d_gate_, mixed + r * ro.mixed, st_);
    }
    return false;
}

void Mtp::forward_head(const float* xw, const float* ss) {
    if (!hc_mix(m_.head_down, m_.head_up, xw, ss, d_P_, d_v_, d_mixed_, q_mix_, HcRows{}))
        gemv2_quantize(d_mixed_, q_mix_, N_EMBD, 1, st_);
    run_b2(b_head_, 1);
    if (dev_mode_ && !std::getenv("Q4D_MTP_OLD_ARGMAX")) {
        argmax_prob(d_logits_, n_head_, d_tv_, d_ti_, d_ts_, d_subids_, d_tok_, dev_tok_out_, dev_prob_out_, st_);
    } else {
        argmax(d_logits_, n_head_, d_tok_, d_tv_, d_ti_, st_);
        if (d_subids_) remap_index(d_tok_, d_subids_, st_);
        if (dev_mode_ && dev_prob_out_) top1_prob(d_logits_, n_head_, dev_prob_out_, st_);
        if (dev_mode_) copy_i32(dev_tok_out_, d_tok_, st_);
        else Q4D_CK(cudaMemcpyAsync(h_tok_, d_tok_, 4, cudaMemcpyDeviceToHost, st_));
    }
}

void Mtp::forward(bool with_head) {
    const LayerW& L = m_.L;
    if (dev_mode_) {
        embed_iq4nl_rows(tok_embd_dev_, tok_row_bytes_, dev_tok_in_, 1, N_EMBD, d_e_, st_);
        Q4D_CK(cudaMemcpyAsync(d_h_, dev_h_in_, HC * N_EMBD * 4, cudaMemcpyDeviceToDevice, st_));
    } else {
        Q4D_CK(cudaMemcpyAsync(d_e_, h_e_, N_EMBD * 4, cudaMemcpyHostToDevice, st_));
    }
    mtp_input(d_e_, d_h_, m_.enorm, m_.hnorm, d_X_, st_);
    gemv2_quantize(d_X_, q_X_, 2 * N_EMBD, HC, st_);
    run_b2(b_eh_, HC);   // eh_proj 逐路：4096 -> 2048，4 路当 4 列
    hc_ss(d_R_, d_ss_, L.hc_attn.norm, d_xw_, st_);
    // QSA（base 为空，全部在自有缓存里）
    if (!hc_mix(L.hc_attn, 0)) gemv2_quantize(d_mixed_, q_mix_, N_EMBD, 1, st_);
    run_b2(b_attn_, 1);
    idx_prep(d_kraw_, d_qraw_, L.idx_q_norm, L.idx_k_norm, d_posn_, nullptr, 0, idx_, d_qi_, st_, 1, compact_);
    idx_score(d_qi_, d_posn_, nullptr, 0, idx_, max_pools_, d_score_, st_, 1, compact_, max_pools_);
    idx_select(d_score_, d_posn_, max_pools_, d_cells_, d_ncells_, st_);
    qsa_prep(d_qg_, d_k_, d_vv_, L.q_norm, L.k_norm, d_posn_, d_qn_, d_agate_, kv_k_, kv_v_, st_);
    qsa_attn(d_qn_, nullptr, nullptr, 0, kv_k_, kv_v_, d_cells_, d_ncells_, d_agate_, d_o_, st_, nullptr, q_o_);
    run_b2(b_out_, 1);
    hc_combine_ss(d_R_, d_y_, nullptr, nullptr, d_v_, d_ss_ + 32, L.hc_ffn.norm, d_xw_, st_);
    const bool qm_ffn = hc_mix(L.hc_ffn, 1);
    // MoE
    { GemvArgs a; a.w = L.gate_inp; a.x = d_mixed_; a.y = d_rl_; gemv(a, st_); }
    if (!b_gu_.plan.rl) router_top8(d_rl_, d_ids_, d_rw_, st_);   // 融合时在 gate/up 专家 kernel 里做
    if (!qm_ffn) gemv2_quantize(d_mixed_, q_mix_, N_EMBD, 1, st_);
    run_b2(b_gu_, 1);
    if (!b_down_.plan.fuse_swiglu) swiglu(d_ge_, d_ue_, d_he_, (TOPK + 1) * FF_EXP, st_, q_he_);
    run_b2(b_down_, 1);
    hc_combine_ss(d_R_, nullptr, d_ye_, d_shg_, d_v_, d_ss_ + 64, m_.head_norm, d_xw_, st_);
    if (with_head) forward_head(d_xw_, d_ss_ + 64);
    advance_pos(d_posn_, st_);
}

// 前缀块：b.e 已是 rows 行嵌入，h 为各行的 h_{p-1}（行距 SR）。只算到 K/V 与索引器缓存写入（位置 pos..pos+rows-1），
// 不做注意力 / FFN / 头（这些位置的残差不需要）。与 forward_merge 的前缀分支相同。
void Mtp::prefix_kv(int rows, const float* h) {
    auto& b = *merge_;
    const LayerW& L = m_.L;
    mtp_input(b.e, h, m_.enorm, m_.hnorm, b.X, st_, rows);
    constexpr int rows_per_eh = 8 / HC;
    for (int r = 0; r < rows; r += rows_per_eh) {
        const int cols = HC * std::min(rows_per_eh, rows - r);
        Gemv2Args eh; eh.a.w = m_.eh_proj; eh.a.x = b.X + r * SX; eh.qx = b.qX + r * (SX / 32);
        eh.a.y = b.R + r * SR; eh.y_stride = N_EMBD;
        gemv2_quantize(eh.a.x, b.qX + r * (SX / 32), 2 * N_EMBD, cols, st_);
        gemv2(eh, cols, st_);
    }
    hc_ss(b.R, b.ss, L.hc_attn.norm, b.xw, st_, rows);
    HcRows ro;
    ro.n = rows; ro.R = ro.xw = SR; ro.P = SP; ro.ss = 32; ro.v = SV;
    ro.mixed = ro.y = ro.ye = N_EMBD; ro.qm = N_EMBD / 32; ro.shg = 1;
    if (!hc_mix(L.hc_attn.down_inject, L.hc_attn.up, b.xw, b.ss, b.P, b.v, b.mixed, b.qmix, ro))
        gemv2_quantize(b.mixed, b.qmix, N_EMBD, rows, st_);
    gemv2_batch(b.attn.d, b.attn.n, b.attn.total, rows, st_);
    idx_prep(b.kraw, b.qraw, L.idx_q_norm, L.idx_k_norm, d_posn_, nullptr, 0, idx_, b.qi, st_, rows, compact_);
    qsa_prep(b.qg, b.k, b.vv, L.q_norm, L.k_norm, d_posn_, b.qn, b.agate, kv_k_, kv_v_, st_, nullptr, rows);
    advance_pos(d_posn_, st_, false, rows);
}

// 提示补算（预填充时逐块调用）：toks 为主机上 rows 个 token（位置 pos_ 起），h_dev 为对应的 h_{p-1}（设备，行距 SR）。
void Mtp::prefill(const int32_t* toks, const float* h_dev, int rows) {
    if (pos_ + rows > max_ctx_) { std::fprintf(stderr, "q4d: MTP ctx full\n"); std::abort(); }
    alloc_merge();
    constexpr int tile = RECUR_SLOTS - 1;
    if (!h_pe_) Q4D_CK(cudaMallocHost(&h_pe_, (size_t) 2 * tile * N_EMBD * 4));
    for (int r0 = 0, k = 0; r0 < rows; r0 += tile, k ^= 1) {
        const int n = std::min(tile, rows - r0);
        float* pe = h_pe_ + (size_t) k * tile * N_EMBD;   // 双缓冲：写下一块时上一块的 H2D 可能还在进行
        Q4D_CK(cudaStreamSynchronize(st_));
        for (int i = 0; i < n; ++i) cpu_row_to_float(w_.tok_embd, toks[r0 + i], pe + (size_t) i * N_EMBD);
        Q4D_CK(cudaMemcpyAsync(merge_->e, pe, (size_t) n * N_EMBD * 4, cudaMemcpyHostToDevice, st_));
        prefix_kv(n, h_dev + (size_t) r0 * SR);
    }
    Q4D_CK(cudaStreamSynchronize(st_));
    pos_ += rows;
}

void Mtp::forward_merge(int rows, const int32_t* draft, const int32_t* next, const float* h) {
    // Fill every accepted cache position. Only the last chunk contributes a
    // hidden state / head to the next draft. Chunk inputs are main-model h.
    constexpr int tile = RECUR_SLOTS - 1;
    while (rows > tile) {
        forward_merge(tile, draft, nullptr, h);
        draft += tile;
        h += tile * SR;
        rows -= tile;
    }
    if (rows == 1) {
        dev_tok_in_ = next;
        dev_h_in_ = h;
        forward(true);
        return;
    }
    auto& b = *merge_;
    const LayerW& L = m_.L;
    // next == nullptr selects a prefix chunk: consume only accepted tokens and fill KV.
    embed_iq4nl_rows(tok_embd_dev_, tok_row_bytes_, draft, rows, N_EMBD, b.e, st_, next);
    if (!next) { prefix_kv(rows, h); return; }
    mtp_input(b.e, h, m_.enorm, m_.hnorm, b.X, st_, rows);
    // eh_proj treats each HC route as a column. GEMV2 can take up to eight columns per launch.
    constexpr int rows_per_eh = 8 / HC;
    for (int r = 0; r < rows; r += rows_per_eh) {
        const int cols = HC * std::min(rows_per_eh, rows - r);
        Gemv2Args eh; eh.a.w = m_.eh_proj; eh.a.x = b.X + r * SX; eh.qx = b.qX + r * (SX / 32);
        eh.a.y = b.R + r * SR; eh.y_stride = N_EMBD;
        gemv2_quantize(eh.a.x, b.qX + r * (SX / 32), 2 * N_EMBD, cols, st_);
        gemv2(eh, cols, st_);
    }
    hc_ss(b.R, b.ss, L.hc_attn.norm, b.xw, st_, rows);
    HcRows ro;
    ro.n = rows; ro.R = ro.xw = SR; ro.P = SP; ro.ss = 32; ro.v = SV;
    ro.mixed = ro.y = ro.ye = N_EMBD; ro.qm = N_EMBD / 32; ro.shg = 1;
    if (!hc_mix(L.hc_attn.down_inject, L.hc_attn.up, b.xw, b.ss, b.P, b.v, b.mixed, b.qmix, ro))
        gemv2_quantize(b.mixed, b.qmix, N_EMBD, rows, st_);
    gemv2_batch(b.attn.d, b.attn.n, b.attn.total, rows, st_);

    // Empty base. Each row selects cells using pos + r, including earlier writes from this batch.
    idx_prep(b.kraw, b.qraw, L.idx_q_norm, L.idx_k_norm, d_posn_, nullptr, 0, idx_, b.qi, st_, rows, compact_);
    if (!next) {
        qsa_prep(b.qg, b.k, b.vv, L.q_norm, L.k_norm, d_posn_, b.qn, b.agate, kv_k_, kv_v_, st_, nullptr, rows);
        advance_pos(d_posn_, st_, false, rows);
        return;
    }
    idx_score(b.qi, d_posn_, nullptr, 0, idx_, max_pools_, b.score, st_, rows, compact_, max_pools_);
    idx_select(b.score, d_posn_, max_pools_, b.cells, b.ncells, st_, rows);
    qsa_prep(b.qg, b.k, b.vv, L.q_norm, L.k_norm, d_posn_, b.qn, b.agate, kv_k_, kv_v_, st_, nullptr, rows);
    qsa_attn(b.qn, nullptr, nullptr, 0, kv_k_, kv_v_, b.cells, b.ncells, b.agate, b.o, st_, nullptr, b.qo, rows);
    gemv2(b.out, rows, st_);
    hc_combine_ss(b.R, b.y, nullptr, nullptr, b.v, b.ss, L.hc_ffn.norm, b.xw, st_, ro);
    const bool qm_ffn = hc_mix(L.hc_ffn.down_inject, L.hc_ffn.up, b.xw, b.ss, b.P, b.v, b.mixed, b.qmix, ro);

    const int slots = rows * TOPK;
    if (L.gate_inp.type == WType::F32 && !std::getenv("Q4D_NO_GATE_ROUTER")) {
        gate_router(L.gate_inp, b.mixed, N_EMBD, b.rl, b.ids, b.rw, rows, rows, slots, b.uids, b.umap, b.uw, st_);
    } else {
        GemvArgs g; g.w = L.gate_inp; g.x = b.mixed; g.y = b.rl;
        if (gemv_emulate_q8() && L.gate_inp.type != WType::F32) {
            for (int r = 0; r < rows; ++r) {
                g.x = b.mixed + r * N_EMBD; g.y = b.rl + r * N_EXPERT; gemv(g, st_);
            }
        } else {
            gemv_rows(g, rows, N_EMBD, N_EXPERT, st_);
        }
        router_union(b.rl, b.ids, b.rw, rows, rows, slots, b.uids, b.umap, b.uw, st_);
    }
    if (!qm_ffn) gemv2_quantize(b.mixed, b.qmix, N_EMBD, rows, st_);
    run_b2(b.gu[rows], rows);
    if (!b.down[rows].plan.fuse_swiglu)
        swiglu(b.ge, b.ue, b.he, (slots + 1) * rows * FF_EXP, st_, b.qhe);
    run_b2(b.down[rows], rows);
    ro.umap = b.umap; ro.yd = b.yd; ro.vmax = rows;
    hc_combine_ss(b.R, nullptr, b.ye, b.shg, b.v, b.ss, m_.head_norm, b.xw, st_, ro);

    const int last = rows - 1;
    Q4D_CK(cudaMemcpyAsync(d_R_, b.R + last * SR, SR * sizeof(float), cudaMemcpyDeviceToDevice, st_));
    forward_head(b.xw + last * SR, b.ss + last * 32);
    advance_pos(d_posn_, st_, false, rows);
}

int32_t Mtp::step(int32_t token, const float* h_dev, bool with_head) {
    if (pos_ >= max_ctx_) { std::fprintf(stderr, "q4d: MTP ctx full\n"); std::abort(); }
    std::vector<float> e(N_EMBD);
    cpu_row_to_float(w_.tok_embd, token, e.data());
    std::memcpy(h_e_, e.data(), N_EMBD * 4);
    Q4D_CK(cudaMemcpyAsync(d_h_, h_dev, HC * N_EMBD * 4, cudaMemcpyDeviceToDevice, st_));
    cudaGraphExec_t& g = with_head ? g_head_ : g_nohead_;
    if (!g) {
        cudaGraph_t gr;
        Q4D_CK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
        forward(with_head);
        Q4D_CK(cudaStreamEndCapture(st_, &gr));
        Q4D_CK(cudaGraphInstantiate(&g, gr, 0));
        cudaGraphDestroy(gr);
    }
    Q4D_CK(cudaGraphLaunch(g, st_));
    Q4D_CK(cudaStreamSynchronize(st_));
    ++pos_;
    return with_head ? *h_tok_ : -1;
}

}  // namespace q4d
