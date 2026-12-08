#include "mtp.hpp"
#include <cstdlib>
#include "gemv.hpp"
#include "kernels.cuh"
#include "qsa_idx.cuh"
#include "spec_kernels.cuh"
#include "ggml.h"
#include <cstring>
#include <vector>

namespace q4d {

namespace {
float* dz(size_t n) { float* p; Q4D_CK(cudaMalloc(&p, n * 4)); Q4D_CK(cudaMemset(p, 0, n * 4)); return p; }
}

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

Mtp::Mtp(const ModelW& w, int max_ctx) : w_(w), m_(w.mtp), max_ctx_(max_ctx) {
    if (!m_.loaded) { std::fprintf(stderr, "q4d: MTP tensors not loaded (llama_model_params.load_mtp)\n"); std::abort(); }
    if (!std::getenv("Q4D_MTP_HC_OLD")) {
        for (HcW* h : {&m_.L.hc_attn, &m_.L.hc_ffn}) { h->down_inject = hc_to_q8_0(h->down_inject); h->up = hc_to_q8_0(h->up); }
        m_.head_down = hc_to_q8_0(m_.head_down); m_.head_up = hc_to_q8_0(m_.head_up);
    }
    Q4D_CK(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
    Q4D_CK(cudaMalloc(&kv_k_, (size_t) max_ctx * 512 * 2)); Q4D_CK(cudaMalloc(&kv_v_, (size_t) max_ctx * 512 * 2));
    Q4D_CK(cudaMalloc(&idx_, (size_t) max_ctx * 256 * 2));
    Q4D_CK(cudaMalloc(&d_posn_, 8)); set_pos(0);
    Q4D_CK(cudaMallocHost(&h_e_, N_EMBD * 4)); Q4D_CK(cudaMallocHost(&h_tok_, 4));
    d_e_ = dz(N_EMBD); d_h_ = dz(HC * N_EMBD); d_X_ = dz(HC * 2 * N_EMBD); d_R_ = dz(HC * N_EMBD); d_xw_ = dz(HC * N_EMBD);
    d_xn_ = dz(HC * N_EMBD); d_P_ = dz(HC * 512); d_ss_ = dz(3 * 32); d_v_ = dz(512); d_lo_ = dz(HC_LR); d_gate_ = dz(HC * N_EMBD);
    d_mixed_ = dz(N_EMBD); d_y_ = dz(N_EMBD);
    d_qg_ = dz(2 * N_HEAD * HEAD_DIM); d_k_ = dz(512); d_vv_ = dz(512); d_kraw_ = dz(IDX_DIM); d_qraw_ = dz(IDX_HEADS * IDX_DIM);
    d_qi_ = dz(IDX_HEADS * IDX_DIM); d_score_ = dz(IDX_MAX_POOLS); d_qn_ = dz(N_HEAD * HEAD_DIM); d_agate_ = dz(N_HEAD * HEAD_DIM);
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
    if (g_head_) cudaGraphExecDestroy(g_head_);
    if (g_nohead_) cudaGraphExecDestroy(g_nohead_);
    cudaStreamDestroy(st_);
}

void Mtp::set_pos(int pos) {
    pos_ = pos;
    const int32_t pn[2] = {pos, pos};   // base 为空：tail 下标 = 位置
    Q4D_CK(cudaMemcpy(d_posn_, pn, sizeof pn, cudaMemcpyHostToDevice));
}

// 通用 HC_MIX：xw/ss 已由上一步写好；head 时用独立的 down（无 inject）
bool Mtp::hc_mix(const HcW& hw, bool head, int slot) {
    float* ss = d_ss_ + slot * 32;
    const WView& dn = head ? hw.down : hw.down_inject;
    static const bool old = std::getenv("Q4D_MTP_HC_OLD") != nullptr;
    if (!old && dn.type == WType::Q8_0 && hw.up.type == WType::Q8_0) {
        // P3a：与主模型相同的两段路径（split 内按路乘 RMS 缩放 -> up_mix 算 lo/up/混合并直接量化成 q8_1）
        GemvArgs a; a.w = dn; a.x = d_xw_; a.x3 = ss; a.xmode = XM_HCNORM; a.y = d_v_;
        gemv_hc_split(a, d_P_, st_);
        hc_up_mix(hw.up, d_P_, dn.out, ss, d_xw_, d_mixed_, d_v_, st_, q_mix_);
        return true;   // q_mix_ 已写好
    }
    hc_xn(d_xw_, ss, d_xn_, st_);
    GemvArgs a; a.w = head ? hw.down : hw.down_inject; a.x = d_xn_; a.y = d_v_; gemv(a, st_);
    hc_lo(d_v_, HC_LR, d_lo_, nullptr, st_);
    GemvArgs b; b.w = hw.up; b.x = d_lo_; b.y = d_gate_; gemv(b, st_);
    hc_mix_out_ss(d_xw_, ss, d_gate_, d_mixed_, st_);
    return false;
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
    if (!hc_mix(L.hc_attn, false, 0)) gemv2_quantize(d_mixed_, q_mix_, N_EMBD, 1, st_);
    run_b2(b_attn_, 1);
    idx_prep(d_kraw_, d_qraw_, L.idx_q_norm, L.idx_k_norm, d_posn_, nullptr, 0, idx_, d_qi_, st_);
    idx_score(d_qi_, d_posn_, nullptr, 0, idx_, max_ctx_ / KPOOL, d_score_, st_);
    idx_select(d_score_, d_posn_, d_cells_, d_ncells_, st_);
    qsa_prep(d_qg_, d_k_, d_vv_, L.q_norm, L.k_norm, d_posn_, d_qn_, d_agate_, kv_k_, kv_v_, st_);
    qsa_attn(d_qn_, nullptr, nullptr, 0, kv_k_, kv_v_, d_cells_, d_ncells_, d_agate_, d_o_, st_, nullptr, q_o_);
    run_b2(b_out_, 1);
    hc_combine_ss(d_R_, d_y_, nullptr, nullptr, d_v_, d_ss_ + 32, L.hc_ffn.norm, d_xw_, st_);
    const bool qm_ffn = hc_mix(L.hc_ffn, false, 1);
    // MoE
    { GemvArgs a; a.w = L.gate_inp; a.x = d_mixed_; a.y = d_rl_; gemv(a, st_); }
    if (!b_gu_.plan.rl) router_top8(d_rl_, d_ids_, d_rw_, st_);   // 融合时在 gate/up 专家 kernel 里做
    if (!qm_ffn) gemv2_quantize(d_mixed_, q_mix_, N_EMBD, 1, st_);
    run_b2(b_gu_, 1);
    if (!b_down_.plan.fuse_swiglu) swiglu(d_ge_, d_ue_, d_he_, (TOPK + 1) * FF_EXP, st_, q_he_);
    run_b2(b_down_, 1);
    hc_combine_ss(d_R_, nullptr, d_ye_, d_shg_, d_v_, d_ss_ + 64, m_.head_norm, d_xw_, st_);
    if (with_head) {
        HcW hh; hh.norm = m_.head_norm; hh.down = m_.head_down; hh.up = m_.head_up;
        if (!hc_mix(hh, true, 2)) gemv2_quantize(d_mixed_, q_mix_, N_EMBD, 1, st_);
        run_b2(b_head_, 1);
        if (dev_mode_ && !std::getenv("Q4D_MTP_OLD_ARGMAX")) {   // argmax + 映射 + 写出 + 概率合成两个 kernel
            argmax_prob(d_logits_, n_head_, d_tv_, d_ti_, d_ts_, d_subids_, d_tok_, dev_tok_out_, dev_prob_out_, st_);
        } else {
            argmax(d_logits_, n_head_, d_tok_, d_tv_, d_ti_, st_);
            if (d_subids_) remap_index(d_tok_, d_subids_, st_);
            if (dev_mode_ && dev_prob_out_) top1_prob(d_logits_, n_head_, dev_prob_out_, st_);
            if (dev_mode_) copy_i32(dev_tok_out_, d_tok_, st_);
            else Q4D_CK(cudaMemcpyAsync(h_tok_, d_tok_, 4, cudaMemcpyDeviceToHost, st_));
        }
    }
    advance_pos(d_posn_, st_);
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
