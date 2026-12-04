#include "mtp.hpp"
#include "gemv.hpp"
#include "kernels.cuh"
#include "qsa_idx.cuh"
#include <cstring>
#include <vector>

namespace q4d {

namespace {
float* dz(size_t n) { float* p; Q4D_CK(cudaMalloc(&p, n * 4)); Q4D_CK(cudaMemset(p, 0, n * 4)); return p; }
}

Mtp::Mtp(const ModelW& w, int max_ctx) : w_(w), m_(w.mtp), max_ctx_(max_ctx) {
    if (!m_.loaded) { std::fprintf(stderr, "q4d: MTP tensors not loaded (llama_model_params.load_mtp)\n"); std::abort(); }
    Q4D_CK(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
    Q4D_CK(cudaMalloc(&kv_k_, (size_t) max_ctx * 512 * 2)); Q4D_CK(cudaMalloc(&kv_v_, (size_t) max_ctx * 512 * 2));
    Q4D_CK(cudaMalloc(&idx_, (size_t) max_ctx * 256 * 2));
    Q4D_CK(cudaMalloc(&d_posn_, 8)); set_pos(0);
    Q4D_CK(cudaMallocHost(&h_e_, N_EMBD * 4)); Q4D_CK(cudaMallocHost(&h_tok_, 4));
    d_e_ = dz(N_EMBD); d_h_ = dz(HC * N_EMBD); d_X_ = dz(HC * 2 * N_EMBD); d_R_ = dz(HC * N_EMBD); d_xw_ = dz(HC * N_EMBD);
    d_xn_ = dz(HC * N_EMBD); d_ss_ = dz(3 * 32); d_v_ = dz(512); d_lo_ = dz(HC_LR); d_gate_ = dz(HC * N_EMBD);
    d_mixed_ = dz(N_EMBD); d_y_ = dz(N_EMBD);
    d_qg_ = dz(2 * N_HEAD * HEAD_DIM); d_k_ = dz(512); d_vv_ = dz(512); d_kraw_ = dz(IDX_DIM); d_qraw_ = dz(IDX_HEADS * IDX_DIM);
    d_qi_ = dz(IDX_HEADS * IDX_DIM); d_score_ = dz(IDX_MAX_POOLS); d_qn_ = dz(N_HEAD * HEAD_DIM); d_agate_ = dz(N_HEAD * HEAD_DIM);
    d_o_ = dz(N_HEAD * HEAD_DIM);
    d_rl_ = dz(N_EXPERT); d_rw_ = dz(TOPK); d_ge_ = dz((TOPK + 1) * FF_EXP); d_ue_ = dz((TOPK + 1) * FF_EXP);
    d_he_ = dz((TOPK + 1) * FF_EXP); d_ye_ = dz((TOPK + 1) * N_EMBD); d_shg_ = dz(1); d_logits_ = dz(N_VOCAB); d_tv_ = dz(256);
    Q4D_CK(cudaMalloc(&d_ids_, TOPK * 4)); Q4D_CK(cudaMalloc(&d_cells_, (IDX_TOPK + KPOOL) * 4)); Q4D_CK(cudaMalloc(&d_ncells_, 4));
    Q4D_CK(cudaMalloc(&d_ti_, 256 * 4)); Q4D_CK(cudaMalloc(&d_tok_, 4));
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
void Mtp::hc_mix(const HcW& hw, bool head, int slot) {
    float* ss = d_ss_ + slot * 32;
    hc_xn(d_xw_, ss, d_xn_, st_);
    GemvArgs a; a.w = head ? hw.down : hw.down_inject; a.x = d_xn_; a.y = d_v_; gemv(a, st_);
    hc_lo(d_v_, HC_LR, d_lo_, nullptr, st_);
    GemvArgs b; b.w = hw.up; b.x = d_lo_; b.y = d_gate_; gemv(b, st_);
    hc_mix_out_ss(d_xw_, ss, d_gate_, d_mixed_, st_);
}

void Mtp::forward(bool with_head) {
    const LayerW& L = m_.L;
    Q4D_CK(cudaMemcpyAsync(d_e_, h_e_, N_EMBD * 4, cudaMemcpyHostToDevice, st_));
    mtp_input(d_e_, d_h_, m_.enorm, m_.hnorm, d_X_, st_);
    for (int s = 0; s < HC; ++s) {   // eh_proj 逐路：4096 -> 2048
        GemvArgs a; a.w = m_.eh_proj; a.x = d_X_ + (size_t) s * 2 * N_EMBD; a.y = d_R_ + s * N_EMBD; gemv(a, st_);
    }
    hc_ss(d_R_, d_ss_, L.hc_attn.norm, d_xw_, st_);
    hc_mix(L.hc_attn, false, 0);
    // QSA（base 为空，全部在自有缓存里）
    { GemvArgs a; a.w = L.attn_q; a.x = d_mixed_; a.y = d_qg_; gemv(a, st_); }
    { GemvArgs a; a.w = L.attn_k; a.x = d_mixed_; a.y = d_k_; gemv(a, st_); }
    { GemvArgs a; a.w = L.attn_v; a.x = d_mixed_; a.y = d_vv_; gemv(a, st_); }
    { GemvArgs a; a.w = L.idx_k; a.x = d_mixed_; a.y = d_kraw_; gemv(a, st_); }
    { GemvArgs a; a.w = L.idx_q; a.x = d_mixed_; a.y = d_qraw_; gemv(a, st_); }
    idx_prep(d_kraw_, d_qraw_, L.idx_q_norm, L.idx_k_norm, d_posn_, nullptr, 0, idx_, d_qi_, st_);
    idx_score(d_qi_, d_posn_, nullptr, 0, idx_, max_ctx_ / KPOOL, d_score_, st_);
    idx_select(d_score_, d_posn_, d_cells_, d_ncells_, st_);
    qsa_prep(d_qg_, d_k_, d_vv_, L.q_norm, L.k_norm, d_posn_, d_qn_, d_agate_, kv_k_, kv_v_, st_);
    qsa_attn(d_qn_, nullptr, nullptr, 0, kv_k_, kv_v_, d_cells_, d_ncells_, d_agate_, d_o_, st_);
    { GemvArgs a; a.w = L.attn_out; a.x = d_o_; a.y = d_y_; gemv(a, st_); }
    hc_combine_ss(d_R_, d_y_, nullptr, nullptr, d_v_, d_ss_ + 32, L.hc_ffn.norm, d_xw_, st_);
    hc_mix(L.hc_ffn, false, 1);
    // MoE
    { GemvArgs a; a.w = L.gate_inp; a.x = d_mixed_; a.y = d_rl_; gemv(a, st_); }
    router_top8(d_rl_, d_ids_, d_rw_, st_);
    for (int k = 0; k < TOPK; ++k) {
        GemvArgs g; g.w = L.gate_exps; g.x = d_mixed_; g.y = d_ge_ + k * FF_EXP; g.mat_ids = d_ids_; g.mat_slot = k; gemv(g, st_);
        GemvArgs u; u.w = L.up_exps; u.x = d_mixed_; u.y = d_ue_ + k * FF_EXP; u.mat_ids = d_ids_; u.mat_slot = k; gemv(u, st_);
    }
    { GemvArgs g; g.w = L.gate_sh; g.x = d_mixed_; g.y = d_ge_ + TOPK * FF_EXP; gemv(g, st_); }
    { GemvArgs u; u.w = L.up_sh; u.x = d_mixed_; u.y = d_ue_ + TOPK * FF_EXP; gemv(u, st_); }
    { GemvArgs s; s.w = L.gate_inp_sh; s.x = d_mixed_; s.y = d_shg_; gemv(s, st_); }
    swiglu(d_ge_, d_ue_, d_he_, (TOPK + 1) * FF_EXP, st_);
    for (int k = 0; k < TOPK; ++k) {
        GemvArgs dn; dn.w = L.down_exps; dn.x = d_he_ + k * FF_EXP; dn.y = d_ye_ + k * N_EMBD; dn.mat_ids = d_ids_;
        dn.mat_slot = k; dn.y_scale = d_rw_; dn.y_scale_idx = k; gemv(dn, st_);
    }
    { GemvArgs dn; dn.w = L.down_sh; dn.x = d_he_ + TOPK * FF_EXP; dn.y = d_ye_ + TOPK * N_EMBD; gemv(dn, st_); }
    hc_combine_ss(d_R_, nullptr, d_ye_, d_shg_, d_v_, d_ss_ + 64, m_.head_norm, d_xw_, st_);
    if (with_head) {
        HcW hh; hh.norm = m_.head_norm; hh.down = m_.head_down; hh.up = m_.head_up;
        hc_mix(hh, true, 2);
        GemvArgs o; o.w = w_.output; o.x = d_mixed_; o.y = d_logits_; gemv(o, st_);
        argmax(d_logits_, N_VOCAB, d_tok_, d_tv_, d_ti_, st_);
        Q4D_CK(cudaMemcpyAsync(h_tok_, d_tok_, 4, cudaMemcpyDeviceToHost, st_));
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
