// M3：T 行验证前向。稠密投影 / 输出投影 / LM head 用 gemv2 按 T 列一次发射（批不变），
// 其余（HC、GDN、QSA、MoE）逐行，用与 T=1 路径完全相同的 kernel，所以每行结果与逐 token 解码逐位一致。
// 状态快照：GDN state / conv 历史 / PLE 历史每行写一个槽；commit(a) 把槽 a 拷回当前状态。
#include "decode.hpp"
#include "gemv.hpp"
#include "kernels.cuh"
#include "qsa_idx.cuh"
#include <cstring>
#include <vector>

namespace q4d {

namespace {
float* vz(size_t n) { float* p; Q4D_CK(cudaMalloc(&p, n * 4)); Q4D_CK(cudaMemset(p, 0, n * 4)); return p; }
int32_t* vzi(size_t n) { int32_t* p; Q4D_CK(cudaMalloc(&p, n * 4)); Q4D_CK(cudaMemset(p, 0, n * 4)); return p; }
// 行距（float / int 个数）
constexpr int SR = HC * N_EMBD, SP = HC * 512, SV = 512, SM = N_EMBD, SSS = (2 * N_LAYER + 1) * 32;
constexpr int SQKVZ = GDN_QKV + GDN_INNER, SBA = 64, SC = GDN_QKV, SG = GDN_HV, SO = 4096, SQG = 2 * N_HEAD * HEAD_DIM;
constexpr int SK = 512, SKR = IDX_DIM, SQR = IDX_HEADS * IDX_DIM, SSC = IDX_MAX_POOLS, SY = N_EMBD, SRL = N_EXPERT;
constexpr int SE = (TOPK + 1) * FF_EXP, SYE = (TOPK + 1) * N_EMBD, SCELL = IDX_TOPK + 8;
constexpr int QM = N_EMBD / 32, QON = GDN_INNER / 32, QO = N_HEAD * HEAD_DIM / 32, QHE = (TOPK + 1) * FF_EXP / 32;
}

void Decoder::alloc_verify() {
    const int V = VMAX;
    v_R_ = vz(V * SR); v_xw_ = vz(V * SR); v_P_ = vz(V * SP); v_v_ = vz(V * SV); v_mixed_ = vz(V * SM); v_ss_ = vz(V * SSS);
    v_qkvz_ = vz(V * SQKVZ); v_ba_ = vz(V * SBA); v_c_ = vz(V * SC); v_beta_ = vz(V * SG); v_g_ = vz(V * SG);
    v_o_ = vz(V * SO); v_on_ = vz(V * SO); v_qg_ = vz(V * SQG); v_k_ = vz(V * SK); v_vv_ = vz(V * SK);
    v_kraw_ = vz(V * SKR); v_qraw_ = vz(V * SQR); v_qi_ = vz(V * SQR); v_score_ = vz(V * SSC);
    v_qn_ = vz(V * SO); v_agate_ = vz(V * SO); v_y_ = vz(V * SY); v_rl_ = vz(V * SRL); v_rw_ = vz(V * 8);
    v_ge_ = vz(V * SE); v_ue_ = vz(V * SE); v_he_ = vz(V * SE); v_ye_ = vz(V * SYE); v_shg_ = vz(V * 8);
    v_x0_ = vz(V * SM); v_pemb_ = vz(V * SM); v_pkey_ = vz(V * SR); v_pval_ = vz(V * SM);
    v_logits_ = vz((size_t) V * N_VOCAB); v_tv_ = vz(V * 256);
    v_ids_ = vzi(V * 8); v_cells_ = vzi(V * SCELL); v_ncells_ = vzi(V * 8); v_ti_ = vzi(V * 256); v_tok_ = vzi(V * 8);
    Q4D_CK(cudaMalloc(&v_qmixed_, V * QM * sizeof(Q8_1Block))); Q4D_CK(cudaMalloc(&v_qon_, V * QON * sizeof(Q8_1Block)));
    Q4D_CK(cudaMalloc(&v_qo_, V * QO * sizeof(Q8_1Block))); Q4D_CK(cudaMalloc(&v_qhe_, V * QHE * sizeof(Q8_1Block)));
    d_vhrow_ = vz(V * SR);
    {
        const size_t nu = (size_t) (UMAX + 1) * V;
        u_ge_ = vz(nu * FF_EXP); u_ue_ = vz(nu * FF_EXP); u_he_ = vz(nu * FF_EXP); u_yd_ = vz(nu * N_EMBD); u_w_ = vz(nu);
        Q4D_CK(cudaMalloc(&u_qhe_, nu * (FF_EXP / 32) * sizeof(Q8_1Block)));
        u_ids_ = vzi(UMAX + 1); u_map_ = vzi(V * 8);
    }
    Q4D_CK(cudaMallocHost(&h_vx0_, V * SM * 4)); Q4D_CK(cudaMallocHost(&h_vpemb_, V * SM * 4)); Q4D_CK(cudaMallocHost(&h_vtok_, V * 4));
    for (int il = 0; il < N_LAYER; ++il)
        if (!is_qsa(il))
            for (int r = 0; r < V; ++r) { S_slot_[il][r] = vz((size_t) GDN_HV * GDN_S * GDN_S); cs_slot_[il][r] = vz((size_t) GDN_QKV * 3); }
    for (int r = 0; r < V; ++r) ple_slot_[r] = vz((size_t) HC * N_EMBD * 9);

    auto J2 = [](const WView& w, const float* x, const Q8_1Block* qx, float* y, size_t ys) {
        Gemv2Args g; g.a.w = w; g.a.x = x; g.a.y = y; g.qx = qx; g.y_stride = ys; return g;
    };
    for (int il = 0; il < N_LAYER; ++il) {
        const LayerW& L = w_.L[il];
        if (!is_qsa(il))
            make_batch2(bv_attn_[il], {J2(L.qkv_gate, v_mixed_, v_qmixed_, v_qkvz_, SQKVZ), J2(L.beta_alpha, v_mixed_, v_qmixed_, v_ba_, SBA)});
        else
            make_batch2(bv_attn_[il], {J2(L.attn_q, v_mixed_, v_qmixed_, v_qg_, SQG), J2(L.attn_k, v_mixed_, v_qmixed_, v_k_, SK),
                                       J2(L.attn_v, v_mixed_, v_qmixed_, v_vv_, SK), J2(L.idx_k, v_mixed_, v_qmixed_, v_kraw_, SKR),
                                       J2(L.idx_q, v_mixed_, v_qmixed_, v_qraw_, SQR)});
        jv_out_[il] = is_qsa(il) ? J2(L.attn_out, v_o_, v_qo_, v_y_, SY) : J2(L.ssm_out, v_on_, v_qon_, v_y_, SY);
        {   // MoE 并集表：每个并集槽一个 job，算全部列（gemv2 列间批不变，所以每行结果与 T=1 逐位相同）
            constexpr int FQ = FF_EXP / 32;
            std::vector<Gemv2Args> gu, dn;
            for (int u = 0; u <= UMAX; ++u) {
                float* ge = u_ge_ + (size_t) u * V * FF_EXP; float* ue = u_ue_ + (size_t) u * V * FF_EXP;
                Gemv2Args g = J2(u < UMAX ? L.gate_exps : L.gate_sh, v_mixed_, v_qmixed_, ge, FF_EXP);
                Gemv2Args up = J2(u < UMAX ? L.up_exps : L.up_sh, v_mixed_, v_qmixed_, ue, FF_EXP);
                const Q8_1Block* qh = u_qhe_ + (size_t) u * V * FQ;
                Gemv2Args d;
                if (u < UMAX) {
                    g.a.mat_ids = up.a.mat_ids = u_ids_; g.a.mat_slot = up.a.mat_slot = u; g.skip_neg = up.skip_neg = 1;
                    d = J2(L.down_exps, nullptr, qh, u_yd_ + (size_t) u * V * N_EMBD, N_EMBD);
                    d.skip_neg = 1; d.a.mat_ids = u_ids_; d.a.mat_slot = u; d.a.y_scale = u_w_ + u * V; d.a.y_scale_idx = 0; d.y_scale_stride = 1;
                } else {
                    d = J2(L.down_sh, nullptr, qh, v_ye_ + TOPK * N_EMBD, SYE);
                }
                if (moe_fuse_enabled()) { d.sg = ge; d.su = ue; }   // 融合 swiglu（默认关）
                gu.push_back(g); gu.push_back(up); dn.push_back(d);
            }
            gu.push_back(J2(L.gate_inp_sh, v_mixed_, v_qmixed_, v_shg_, 8));
            make_batch2(bv_gu_[il], gu);
            make_batch2(bv_down_[il], dn);
        }
    }
    jv_head_ = J2(w_.output, v_mixed_, v_qmixed_, v_logits_, N_VOCAB);
}

// T 行一起做 HC_MIX，沿用 T=1 的 lane 累加和归约顺序。
void Decoder::hc_mix_v(const HcW& hw, bool head, int slot, int T) {
    GemvArgs a; a.w = head ? hw.down : hw.down_inject; a.x = v_xw_; a.x3 = v_ss_ + slot * 32; a.xmode = XM_HCNORM;
    if (T == 1 && hc_fuse_scratch_ && hc_mix_fused(a.w, hw.up, a.x3, a.x, v_mixed_, v_v_, v_qmixed_, hc_fuse_scratch_, st_)) return;
    gemv_hc_split(a, v_P_, st_, T, SR, SP);
    HcRows ro; ro.n = T; ro.P = SP; ro.ss = SSS; ro.xw = SR; ro.mixed = SM; ro.v = SV; ro.qm = QM;
    hc_up_mix(hw.up, v_P_, a.w.out, a.x3, a.x, v_mixed_, v_v_, st_, v_qmixed_, ro);
}

void Decoder::verify_forward(int T) {
    auto SS = [&](int r, int slot) { return v_ss_ + r * SSS + slot * 32; };
    if (dev_mode_) {   // GPU 常驻循环：token 在设备上
        embed_iq4nl_rows(tok_embd_dev_, tok_row_bytes_, d_vtok_in_, T, N_EMBD, v_x0_, st_);
        ple_rows(ple_dev_, d_hist_, d_posn_, d_vtok_in_, T, v_pemb_, st_);
    } else {
        Q4D_CK(cudaMemcpyAsync(v_x0_, h_vx0_, (size_t) T * SM * 4, cudaMemcpyHostToDevice, st_));
        Q4D_CK(cudaMemcpyAsync(v_pemb_, h_vpemb_, (size_t) T * SM * 4, cudaMemcpyHostToDevice, st_));
    }
    for (int r = 0; r < T; ++r) hc_init_ss(v_R_ + r * SR, v_x0_ + r * SM, SS(r, 0), w_.L[0].hc_attn.norm, v_xw_ + r * SR, st_);
    for (int il = 0; il < N_LAYER; ++il) {
        const LayerW& L = w_.L[il];
        for (int r = 0; r < T; ++r) {
            if (il == 1) {
                GemvArgs a; a.w = L.ple_key; a.x = v_pemb_ + r * SM; a.y = v_pkey_ + r * SR; gemv(a, st_);
                GemvArgs b; b.w = L.ple_value; b.x = v_pemb_ + r * SM; b.y = v_pval_ + r * SM; gemv(b, st_);
                ple_apply(v_R_ + r * SR, v_pkey_ + r * SR, v_pval_ + r * SM, L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv,
                          L.ple_conv1d, r == 0 ? d_ple_hist_ : ple_slot_[r - 1], st_, SS(r, 2 * il), L.hc_attn.norm,
                          v_xw_ + r * SR, ple_slot_[r]);
            }
        }
        hc_mix_v(L.hc_attn, false, 2 * il, T);
        gemv2_batch(bv_attn_[il].d, (int) bv_attn_[il].h.size(), bv_attn_[il].total, T, st_);
        if (!is_qsa(il)) {
            for (int r = 0; r < T; ++r)
                gdn_pre(v_qkvz_ + r * SQKVZ, r == 0 ? d_cs_[il] : cs_slot_[il][r - 1], L.ssm_conv1d, v_c_ + r * SC, v_ba_ + r * SBA,
                        L.ssm_dt, L.ssm_a, v_beta_ + r * SG, v_g_ + r * SG, st_, cs_slot_[il][r]);
            static_assert(VMAX <= 4, "GdnRows::So");
            GdnRows gr; gr.n = T; gr.c = v_c_; gr.beta = v_beta_; gr.g = v_g_; gr.o = v_o_; gr.sc = SC; gr.sb = SG; gr.so = SO;
            for (int r = 0; r < T; ++r) gr.So[r] = S_slot_[il][r];
            gdn_recur_rows(d_S_[il], gr, st_);
            gdn_out_norm(v_o_, v_qkvz_ + GDN_QKV, L.ssm_norm, v_on_, st_, v_qon_, T, SO, SQKVZ, QON);
        }
        for (int r = 0; r < T && is_qsa(il); ++r) {
            {
                idx_prep(v_kraw_ + r * SKR, v_qraw_ + r * SQR, L.idx_q_norm, L.idx_k_norm, d_posn_, idx_base_[il], n_base_,
                         idx_tail_[il], v_qi_ + r * SQR, st_, r);
                idx_score(v_qi_ + r * SQR, d_posn_, idx_base_[il], n_base_, idx_tail_[il], (n_base_ + max_tail_) / KPOOL,
                          v_score_ + r * SSC, st_, r);
                idx_select(v_score_ + r * SSC, d_posn_, v_cells_ + r * SCELL, v_ncells_ + r * 8, st_, r);
                qsa_prep(v_qg_ + r * SQG, v_k_ + r * SK, v_vv_ + r * SK, L.q_norm, L.k_norm, d_posn_, v_qn_ + r * SO,
                         v_agate_ + r * SO, tail_k_[il], tail_v_[il], st_, nullptr, r);
                qsa_attn(v_qn_ + r * SO, kv_k_[il], kv_v_[il], n_base_, tail_k_[il], tail_v_[il], v_cells_ + r * SCELL,
                         v_ncells_ + r * 8, v_agate_ + r * SO, v_o_ + r * SO, st_, nullptr, v_qo_ + r * QO);
            }
        }
        gemv2(jv_out_[il], T, st_);
        HcRows rc; rc.n = T; rc.R = SR; rc.y = SY; rc.ye = SYE; rc.shg = 8; rc.v = SV; rc.ss = SSS; rc.xw = SR;
        hc_combine_ss(v_R_, v_y_, nullptr, nullptr, v_v_, SS(0, 2 * il + 1), L.hc_ffn.norm, v_xw_, st_, rc);
        hc_mix_v(L.hc_ffn, false, 2 * il + 1, T);
        { GemvArgs a; a.w = L.gate_inp; a.x = v_mixed_; a.y = v_rl_; gemv_rows(a, T, SM, SRL, st_); }
        router_union(v_rl_, v_ids_, v_rw_, T, VMAX, UMAX, u_ids_, u_map_, u_w_, st_);   // 路由 + 并集一个 kernel
        run2(bv_gu_[il], T);
        if (!bv_down_[il].plan.fuse_swiglu) swiglu(u_ge_, u_ue_, u_he_, (UMAX + 1) * VMAX * FF_EXP, st_, u_qhe_);
        run2(bv_down_[il], T);
        {   // MoE 汇总直接按 umap 读并集输出（省掉 moe_gather）
            HcRows rm = rc; rm.umap = u_map_; rm.yd = u_yd_; rm.vmax = VMAX;
            hc_combine_ss(v_R_, nullptr, v_ye_, v_shg_, v_v_, SS(0, 2 * il + 2),
                          il + 1 < N_LAYER ? w_.L[il + 1].hc_attn.norm : w_.hc_head.norm, v_xw_, st_, rm);
        }
    }
    Q4D_CK(cudaMemcpyAsync(d_vhrow_, v_R_, (size_t) T * SR * 4, cudaMemcpyDeviceToDevice, st_));
    hc_mix_v(w_.hc_head, true, 2 * N_LAYER, T);
    gemv2(jv_head_, T, st_);
    for (int r = 0; r < T; ++r) argmax(v_logits_ + (size_t) r * N_VOCAB, N_VOCAB, v_tok_ + r, v_tv_ + r * 256, v_ti_ + r * 256, st_);
    if (!dev_mode_) Q4D_CK(cudaMemcpyAsync(h_vtok_, v_tok_, (size_t) T * 4, cudaMemcpyDeviceToHost, st_));
}

void Decoder::verify(const int32_t* tokens, int T, int32_t* out_tok) {
    if (T < 1 || T > VMAX) { std::fprintf(stderr, "q4d: verify T=%d out of range\n", T); std::abort(); }
    if (n_tail_ + T > max_tail_) { std::fprintf(stderr, "q4d: tail full\n"); std::abort(); }
    // 每行的嵌入；PLE 的前驱 token 包括本批前面的行
    const size_t h0 = hist_.size();
    for (int r = 0; r < T; ++r) {
        std::vector<float> x0, pe;
        host_embed(tokens[r], x0, pe);
        std::memcpy(h_vx0_ + r * SM, x0.data(), SM * 4);
        std::memcpy(h_vpemb_ + r * SM, pe.data(), SM * 4);
        hist_.push_back(tokens[r]);
    }
    hist_.resize(h0);
    vT_ = T; vtok_.assign(tokens, tokens + T);
    if (!vgraph_[T]) {
        cudaGraph_t g;
        Q4D_CK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
        verify_forward(T);
        Q4D_CK(cudaStreamEndCapture(st_, &g));
        Q4D_CK(cudaGraphInstantiate(&vgraph_[T], g, 0));
        cudaGraphDestroy(g);
    }
    Q4D_CK(cudaGraphLaunch(vgraph_[T], st_));
    Q4D_CK(cudaStreamSynchronize(st_));
    for (int r = 0; r < T; ++r) out_tok[r] = h_vtok_[r];
}

void Decoder::commit(int a) {
    if (a < 0 || a >= vT_) { std::fprintf(stderr, "q4d: commit a=%d out of range (T=%d)\n", a, vT_); std::abort(); }
    for (int il = 0; il < N_LAYER; ++il) {
        if (is_qsa(il)) continue;
        Q4D_CK(cudaMemcpyAsync(d_S_[il], S_slot_[il][a], (size_t) GDN_HV * GDN_S * GDN_S * 4, cudaMemcpyDeviceToDevice, st_));
        Q4D_CK(cudaMemcpyAsync(d_cs_[il], cs_slot_[il][a], (size_t) GDN_QKV * 3 * 4, cudaMemcpyDeviceToDevice, st_));
    }
    Q4D_CK(cudaMemcpyAsync(d_ple_hist_, ple_slot_[a], (size_t) HC * N_EMBD * 9 * 4, cudaMemcpyDeviceToDevice, st_));
    for (int r = 0; r <= a; ++r) hist_.push_back(vtok_[r]);
    n_tail_ += a + 1;
    const int32_t pn[2] = {n_base_ + n_tail_, n_tail_};
    Q4D_CK(cudaMemcpyAsync(d_posn_, pn, sizeof pn, cudaMemcpyHostToDevice, st_));
    Q4D_CK(cudaStreamSynchronize(st_));
}

}  // namespace q4d
