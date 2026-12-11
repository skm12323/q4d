// T 行验证前向。GDN / PLE 状态沿行推进，QSA 按行限制池化块和 cell 的可见范围。
// Write row r to (current + r + 1) modulo the ring selected by T.
#include "decode.hpp"
#include <cstdlib>
#include <algorithm>
#include "gemv.hpp"
#include "kernels.cuh"
#include "qsa_idx.cuh"
#include <cstring>
#include <utility>
#include <vector>

namespace q4d {

namespace {
// 行距（float / int 个数）
constexpr int SR = HC * N_EMBD, SP = HC * 512, SV = 512, SM = N_EMBD, SSS = (2 * N_LAYER + 1) * 32;
constexpr int SQKVZ = GDN_QKV + GDN_INNER, SBA = 2 * GDN_HV, SC = GDN_QKV, SG = GDN_HV, SO = GDN_INNER, SQG = 2 * N_HEAD * HEAD_DIM;
constexpr int SK = 512, SKR = IDX_DIM, SQR = IDX_HEADS * IDX_DIM, SSC = IDX_MAX_POOLS, SY = N_EMBD, SRL = N_EXPERT;
constexpr int SE = (TOPK + 1) * FF_EXP, SYE = (TOPK + 1) * N_EMBD;
static_assert(SO == N_HEAD * HEAD_DIM);
constexpr int QM = N_EMBD / 32, QON = GDN_INNER / 32, QO = N_HEAD * HEAD_DIM / 32, QHE = (TOPK + 1) * FF_EXP / 32;
// Only for plain dense projections. All three arrays have packed input
// columns and the caller supplies the output row stride.
Gemv2Args dense_offset(Gemv2Args j, int row) {
    j.a.x += (size_t) row * j.a.w.in;
    j.qx += (size_t) row * (j.a.w.in / 32);
    j.a.y += (size_t) row * j.y_stride;
    return j;
}

void verify_dense(const Gemv2Args& j, int rows, cudaStream_t st) {
    if (!deep_chunk_old() && rows <= VMAX_DEEP) {
        gemv2(j, rows, st);
        return;
    }
    gemv2(j, std::min(rows, 8), st);
    if (rows > 8) gemv2(dense_offset(j, 8), rows - 8, st);
}
}  // namespace

void Decoder::alloc_verify() {
    const int V = verify_rows_;
    auto alloc = [this](auto** p, size_t bytes) {
        Q4D_CK(cudaMalloc(p, bytes));
        verify_allocations_.push_back(*p);
    };
    auto vz = [&](size_t n) {
        float* p;
        alloc(&p, n * sizeof(*p));
        Q4D_CK(cudaMemset(p, 0, n * sizeof(*p)));
        return p;
    };
    auto vzi = [&](size_t n) {
        int32_t* p;
        alloc(&p, n * sizeof(*p));
        Q4D_CK(cudaMemset(p, 0, n * sizeof(*p)));
        return p;
    };
    v_R_ = vz(V * SR); v_xw_ = vz(V * SR); v_P_ = vz(V * SP); v_v_ = vz(V * SV); v_mixed_ = vz(V * SM); v_ss_ = vz(V * SSS);
    v_qkvz_ = vz(V * SQKVZ); v_ba_ = vz(V * SBA); v_c_ = vz(V * SC); v_beta_ = vz(V * SG); v_g_ = vz(V * SG);
    v_o_ = vz(V * SO); v_on_ = vz(V * SO); v_qg_ = vz(V * SQG); v_k_ = vz(V * SK); v_vv_ = vz(V * SK);
    v_kraw_ = vz(V * SKR); v_qraw_ = vz(V * SQR); v_qi_ = vz(V * SQR); v_score_ = vz(V * SSC);
    v_qn_ = vz(V * SO); v_agate_ = vz(V * SO); v_y_ = vz(V * SY); v_rl_ = vz(V * SRL); v_rw_ = vz(V * 8);
    v_ge_ = vz(V * SE); v_ue_ = vz(V * SE); v_he_ = vz(V * SE); v_ye_ = vz(V * SYE); v_shg_ = vz(V * 8);
    v_x0_ = vz(V * SM); v_pemb_ = vz(V * SM); v_pkey_ = vz(V * SR); v_pval_ = vz(V * SM);
    v_logits_ = vz((size_t) V * N_VOCAB); v_tv_ = vz(V * 256);
    v_ids_ = vzi(V * 8); v_cells_ = vzi(V * IDX_CELL_STRIDE); v_ncells_ = vzi(V * IDX_COUNT_STRIDE);
    v_ti_ = vzi(V * 256); v_tok_ = vzi(V * 8);
    alloc(&v_qmixed_, V * QM * sizeof(Q8_1Block)); alloc(&v_qon_, V * QON * sizeof(Q8_1Block));
    alloc(&v_qo_, V * QO * sizeof(Q8_1Block)); alloc(&v_qhe_, V * QHE * sizeof(Q8_1Block));
    d_vhrow_ = vz(V * SR);
    {
        const int uv_max = std::max(V, VMAX);
        const int uu_max = uv_max * TOPK;
        const size_t nu = (size_t) (uu_max + 1) * uv_max;
        u_ge_ = vz(nu * FF_EXP); u_ue_ = vz(nu * FF_EXP); u_he_ = vz(nu * FF_EXP); u_yd_ = vz(nu * N_EMBD); u_w_ = vz(nu);
        alloc(&u_qhe_, nu * (FF_EXP / 32) * sizeof(Q8_1Block));
        u_ids_ = vzi(uu_max + 1); u_map_ = vzi(uv_max * TOPK);
        const char* old = std::getenv("Q4D_EXPERT_DEEP_OLD");
        const char* gate_debug = std::getenv("Q4D_GATE_DBG");
        if (V > VMAX && !(old && old[0] == '1') && !std::getenv("Q4D_GATE_DEEP_OLD")
            && !std::getenv("Q4D_EXPERT_ALLROWS") && !(gate_debug && std::atoi(gate_debug)))
            alloc(&u_tasks_, sizeof(DeepExpertTasks));
    }
    Q4D_CK(cudaMallocHost(&h_vx0_, V * SM * 4)); Q4D_CK(cudaMallocHost(&h_vpemb_, V * SM * 4)); Q4D_CK(cudaMallocHost(&h_vtok_, V * 4));

    auto batch = [this](Batch2& b, std::vector<Gemv2Args> jobs) {
        make_batch2(b, std::move(jobs));
        verify_allocations_.push_back(b.d);
    };
    auto J2 = [](const WView& w, const float* x, const Q8_1Block* qx, float* y, size_t ys) {
        Gemv2Args g; g.a.w = w; g.a.x = x; g.a.y = y; g.qx = qx; g.y_stride = ys; return g;
    };
    for (int il = 0; il < N_LAYER; ++il) {
        const LayerW& L = w_.L[il];
        if (!is_qsa(il))
            batch(bv_attn_[il], {J2(L.qkv_gate, v_mixed_, v_qmixed_, v_qkvz_, SQKVZ), J2(L.beta_alpha, v_mixed_, v_qmixed_, v_ba_, SBA)});
        else
            batch(bv_attn_[il], {J2(L.attn_q, v_mixed_, v_qmixed_, v_qg_, SQG), J2(L.attn_k, v_mixed_, v_qmixed_, v_k_, SK),
                                       J2(L.attn_v, v_mixed_, v_qmixed_, v_vv_, SK), J2(L.idx_k, v_mixed_, v_qmixed_, v_kraw_, SKR),
                                       J2(L.idx_q, v_mixed_, v_qmixed_, v_qraw_, SQR)});
        jv_out_[il] = is_qsa(il) ? J2(L.attn_out, v_o_, v_qo_, v_y_, SY) : J2(L.ssm_out, v_on_, v_qon_, v_y_, SY);
        if (V > 8) {
            auto jobs = bv_attn_[il].h;
            for (auto& j : jobs) j = dense_offset(j, 8);
            batch(bv_attn_tail_[il], std::move(jobs));
        }
        expert_tiles_[il].resize((V + VMAX - 1) / VMAX);
        for (int first = 0; first < V; first += VMAX) {
            auto& tile = expert_tiles_[il][first / VMAX];
            const float* mixed = v_mixed_ + first * SM;
            const Q8_1Block* qm = v_qmixed_ + first * QM;
            for (int t = 1; t <= std::min(VMAX, V - first); ++t) {
                constexpr int FQ = FF_EXP / 32;
                // 实测（GPU 循环内，开 PDL）：T=3 裁到 24 槽快约 80 µs；T=2 裁到 16 槽反而慢约 80 µs（kernel 本身不慢，差在 PDL 重叠），故 T=2 仍用 32 槽
                const int ut = t == 2 ? 4 * TOPK : t * TOPK;
                std::vector<Gemv2Args> gu, dn;
                for (int u = 0; u <= UMAX; ++u) {
                    if (u >= ut && u < UMAX) continue;
                    float* ge = u_ge_ + (size_t) u * VMAX * FF_EXP; float* ue = u_ue_ + (size_t) u * VMAX * FF_EXP;
                    Gemv2Args g = J2(u < UMAX ? L.gate_exps : L.gate_sh, mixed, qm, ge, FF_EXP);
                    Gemv2Args up = J2(u < UMAX ? L.up_exps : L.up_sh, mixed, qm, ue, FF_EXP);
                    const Q8_1Block* qh = u_qhe_ + (size_t) u * VMAX * FQ;
                    Gemv2Args d;
                    if (u < UMAX) {
                        g.a.mat_ids = up.a.mat_ids = u_ids_; g.a.mat_slot = up.a.mat_slot = u; g.skip_neg = up.skip_neg = 1;
                        d = J2(L.down_exps, nullptr, qh, u_yd_ + (size_t) u * VMAX * N_EMBD, N_EMBD);
                        d.skip_neg = 1; d.a.mat_ids = u_ids_; d.a.mat_slot = u; d.a.y_scale = u_w_ + u * VMAX; d.a.y_scale_idx = 0; d.y_scale_stride = 1;
                        if (!std::getenv("Q4D_EXPERT_ALLROWS")) g.umap = up.umap = d.umap = u_map_;   // P3b：只算命中的行
                    } else {
                        d = J2(L.down_sh, nullptr, qh, v_ye_ + TOPK * N_EMBD, SYE);
                    }
                    if (moe_fuse_enabled()) { d.sg = ge; d.su = ue; }   // 融合 swiglu（默认关）
                    gu.push_back(g); gu.push_back(up); dn.push_back(d);
                }
                gu.push_back(J2(L.gate_inp_sh, mixed, qm, v_shg_, 8));
                batch(tile.gu[t], std::move(gu));
                batch(tile.down[t], std::move(dn));
            }
        }
        if (V > VMAX) {
            constexpr int FQ = FF_EXP / 32;
            const bool all_rows = std::getenv("Q4D_EXPERT_ALLROWS") != nullptr;
            for (int t = VMAX + 1; t <= V; ++t) {
                const int ut = t * TOPK;
                std::vector<Gemv2Args> gu, dn;
                gu.reserve(2 * (ut + 1) + 1);
                dn.reserve(ut + 1);
                for (int u = 0; u <= ut; ++u) {
                    float* ge = u_ge_ + (size_t) u * t * FF_EXP;
                    float* ue = u_ue_ + (size_t) u * t * FF_EXP;
                    Gemv2Args g = J2(u < ut ? L.gate_exps : L.gate_sh, v_mixed_, v_qmixed_, ge, FF_EXP);
                    Gemv2Args up = J2(u < ut ? L.up_exps : L.up_sh, v_mixed_, v_qmixed_, ue, FF_EXP);
                    const Q8_1Block* qh = u_qhe_ + (size_t) u * t * FQ;
                    Gemv2Args d;
                    if (u < ut) {
                        g.a.mat_ids = up.a.mat_ids = u_ids_; g.a.mat_slot = up.a.mat_slot = u; g.skip_neg = up.skip_neg = 1;
                        d = J2(L.down_exps, nullptr, qh, u_yd_ + (size_t) u * t * N_EMBD, N_EMBD);
                        d.skip_neg = 1; d.a.mat_ids = u_ids_; d.a.mat_slot = u;
                        d.a.y_scale = u_w_ + (size_t) u * t; d.a.y_scale_idx = 0; d.y_scale_stride = 1;
                        if (!all_rows) g.umap = up.umap = d.umap = u_map_;
                    } else {
                        d = J2(L.down_sh, nullptr, qh, v_ye_ + TOPK * N_EMBD, SYE);
                    }
                    if (moe_fuse_enabled()) { d.sg = ge; d.su = ue; }
                    gu.push_back(g); gu.push_back(up); dn.push_back(d);
                }
                gu.push_back(J2(L.gate_inp_sh, v_mixed_, v_qmixed_, v_shg_, 8));
                batch(deep_gu_[il][t], std::move(gu));
                batch(deep_down_[il][t], std::move(dn));
            }
        }
    }
    jv_head_ = J2(w_.output, v_mixed_, v_qmixed_, v_logits_, N_VOCAB);
}

// T 行一起做 HC_MIX（每行与 T=1 的同一 kernel 逐位相同）
void Decoder::hc_mix_v(const HcW& hw, bool head, int slot, int T) {
    GemvArgs a; a.w = head ? hw.down : hw.down_inject; a.x = v_xw_; a.x3 = v_ss_ + slot * 32; a.xmode = XM_HCNORM;
    gemv_hc_split(a, v_P_, st_, T, SR, SP);
    HcRows ro; ro.n = T; ro.P = SP; ro.ss = SSS; ro.xw = SR; ro.mixed = SM; ro.v = SV; ro.qm = QM;
    hc_up_mix(hw.up, v_P_, a.w.out, v_ss_ + slot * 32, v_xw_, v_mixed_, v_v_, st_, v_qmixed_, ro);
}

void Decoder::verify_forward(int T) {
    auto SS = [&](int r, int slot) { return v_ss_ + r * SSS + slot * 32; };
    const bool fused = gdn_fused_enabled();
    const auto* current = recur_slot_dev();
    if (dev_mode_) {   // GPU 常驻循环：token 在设备上
        embed_iq4nl_rows(tok_embd_dev_, tok_row_bytes_, d_vtok_in_, T, N_EMBD, v_x0_, st_);
        ple_rows(ple_dev_, d_hist_, d_posn_, d_vtok_in_, T, v_pemb_, st_);
    } else {
        Q4D_CK(cudaMemcpyAsync(v_x0_, h_vx0_, (size_t) T * SM * 4, cudaMemcpyHostToDevice, st_));
        Q4D_CK(cudaMemcpyAsync(v_pemb_, h_vpemb_, (size_t) T * SM * 4, cudaMemcpyHostToDevice, st_));
    }
    const bool deep_old = deep_chunk_old();
    const bool deep_dense = !deep_old && T > VMAX;
    if (!deep_old && T > VMAX) {
        hc_init_ss(v_R_, v_x0_, SS(0, 0), w_.L[0].hc_attn.norm, v_xw_, st_, T, SR, SM, SSS);
    } else {
        for (int r = 0; r < T; ++r) hc_init_ss(v_R_ + r * SR, v_x0_ + r * SM, SS(r, 0), w_.L[0].hc_attn.norm, v_xw_ + r * SR, st_);
    }
    for (int il = 0; il < N_LAYER; ++il) {
        const LayerW& L = w_.L[il];
        if (il == 1) {   // PLE 的两个投影 T 行一次发射（每行与单行逐位相同）；ple_apply 有行间卷积历史依赖，仍按行
            GemvArgs a; a.w = L.ple_key; a.x = v_pemb_; a.y = v_pkey_; gemv_rows(a, T, SM, SR, st_);
            GemvArgs b; b.w = L.ple_value; b.x = v_pemb_; b.y = v_pval_; gemv_rows(b, T, SM, SM, st_);
        }
        static const bool ple_rows_old = std::getenv("Q4D_PLE_ROWS_OLD") != nullptr;
        if (il == 1 && T > VMAX && !ple_rows_old)
            ple_apply_rows(v_R_, v_pkey_, v_pval_, L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv, L.ple_conv1d, d_ple_hist_, st_,
                           SS(0, 2 * il), L.hc_attn.norm, v_xw_, current, T, SR, SR, SM, SSS, SR);
        else for (int r = 0; r < T; ++r) {
            if (il == 1) {
                ple_apply(v_R_ + r * SR, v_pkey_ + r * SR, v_pval_ + r * SM, L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv,
                          L.ple_conv1d, d_ple_hist_, st_, SS(r, 2 * il), L.hc_attn.norm, v_xw_ + r * SR, current, r, T > VMAX);
            }
        }
        hc_mix_v(L.hc_attn, false, 2 * il, T);
        if (!deep_old) {
            const auto& b = bv_attn_[il];
            const int n = (int) b.h.size();
            if (!deep_dense || !gemv2_dense_deep(b.h.data(), n, T, st_))
                gemv2_batch(b.d, n, b.total, T, st_);
        } else {
            gemv2_batch(bv_attn_[il].d, (int) bv_attn_[il].h.size(), bv_attn_[il].total, std::min(T, 8), st_);
            if (T > 8) {
                const auto& b = bv_attn_tail_[il];
                gemv2_batch(b.d, (int)b.h.size(), b.total, T - 8, st_);
            }
        }
        if (!is_qsa(il)) {
            if (T > VMAX && gdn_deep_enabled()) {
                gdn_fused_deep(d_S_[il], d_cs_[il], v_qkvz_, L.ssm_conv1d, v_ba_, L.ssm_dt, L.ssm_a, L.ssm_norm,
                               v_c_, v_beta_, v_g_, v_on_, v_qon_, current, T, st_);
            } else if (fused) {
                gdn_fused(d_S_[il], d_cs_[il], v_qkvz_, L.ssm_conv1d, v_ba_, L.ssm_dt, L.ssm_a, L.ssm_norm,
                          nullptr, v_on_, v_qon_, current, T, st_);
            } else {
                gdn_pre_rows(v_qkvz_, d_cs_[il], L.ssm_conv1d, v_c_, v_ba_, L.ssm_dt, L.ssm_a,
                             v_beta_, v_g_, current, T, st_);
                gdn_recur_rows(d_S_[il], v_c_, v_beta_, v_g_, v_o_, current, T, st_);
                gdn_out_norm(v_o_, v_qkvz_ + GDN_QKV, L.ssm_norm, v_on_, st_, v_qon_, T, SO, SQKVZ, QON);
            }
        } else {
            idx_prep(v_kraw_, v_qraw_, L.idx_q_norm, L.idx_k_norm, d_posn_, idx_base_[il], n_base_, idx_tail_[il], v_qi_, st_, T);
            idx_score(v_qi_, d_posn_, idx_base_[il], n_base_, idx_tail_[il], (n_base_ + max_tail_) / KPOOL, v_score_, st_, T, pool_c_[il], npb_);
            idx_select(v_score_, d_posn_, v_cells_, v_ncells_, st_, T, (n_base_ + max_tail_) / KPOOL);
            qsa_prep(v_qg_, v_k_, v_vv_, L.q_norm, L.k_norm, d_posn_, v_qn_, v_agate_, tail_k_[il], tail_v_[il], st_, nullptr, T);
            attend(il, v_qn_, v_cells_, v_ncells_, v_agate_, v_o_, nullptr, v_qo_, T);
        }
        if (!deep_dense || !gemv2_dense_deep(&jv_out_[il], 1, T, st_))
            verify_dense(jv_out_[il], T, st_);
        HcRows rc; rc.n = T; rc.R = SR; rc.y = SY; rc.ye = SYE; rc.shg = 8; rc.v = SV; rc.ss = SSS; rc.xw = SR;
        hc_combine_ss(v_R_, v_y_, nullptr, nullptr, v_v_, SS(0, 2 * il + 1), L.hc_ffn.norm, v_xw_, st_, rc);
        hc_mix_v(L.hc_ffn, false, 2 * il + 1, T);
        const bool deep_moe = !deep_old && T > VMAX && L.gate_inp.type == WType::F32 && SRL == N_EXPERT
                              && !std::getenv("Q4D_NO_GATE_ROUTER") && !std::getenv("Q4D_GATE_OLD");
        if (deep_moe) {
            const int ut = T * TOPK;
            const auto& gu = deep_gu_[il][T];
            const auto& dn = deep_down_[il][T];
            // 任务表版专家 kernel（同任务条带相邻排列后 T = 5..13 都比旧深窗 kernel 快）；Q4D_EXPERT_GROUPS_T 调起用的最小 T，Q4D_EXPERT_DEEP_OLD=1 回退
            static const int groups_t = [] { const char* e = std::getenv("Q4D_EXPERT_GROUPS_T"); return e ? std::atoi(e) : 5; }();
            DeepExpertTasks* tasks = (T >= groups_t && (gu.plan.v3 || dn.plan.v3)) ? u_tasks_ : nullptr;
            gate_router(L.gate_inp, v_mixed_, SM, v_rl_, v_ids_, v_rw_, T, T, ut, u_ids_, u_map_, u_w_, st_, tasks);
            run2(gu, T, tasks);
            if (std::getenv("Q4D_DBG_EXPERT_TWICE")) run2(gu, T, tasks);
            if (!dn.plan.fuse_swiglu || !dn.plan.v3) {   // 深窗非 v3 回退到 gemv2_batch，不消费 sg/su，必须先跑 SwiGLU
                if (gu.plan.stripes && dn.plan.stripes && dn.plan.v3 && !std::getenv("Q4D_EXPERT_ALLROWS")) {
                    // These down jobs consume only q8_1. Deep2 can omit the FP32 intermediate store.
                    swiglu_umap(u_ge_, u_ue_, tasks && expert_deep2_enabled() ? nullptr : u_he_,
                                u_map_, T, T, ut, st_, u_qhe_);
                } else {
                    swiglu(u_ge_, u_ue_, u_he_, (ut + 1) * T * FF_EXP, st_, u_qhe_);
                }
            }
            run2(dn, T, tasks);
            if (std::getenv("Q4D_DBG_EXPERT_TWICE")) run2(dn, T, tasks);
            HcRows rm = rc; rm.n = T; rm.umap = u_map_; rm.yd = u_yd_; rm.vmax = T;
            hc_combine_ss(v_R_, nullptr, v_ye_, v_shg_, v_v_, SS(0, 2 * il + 2),
                          il + 1 < N_LAYER ? w_.L[il + 1].hc_attn.norm : w_.hc_head.norm, v_xw_, st_, rm);
        } else {
            // Finish a tile before reusing the union, expert outputs and routing weights.
            for (int first = 0; first < T; first += VMAX) {
                const int rows = std::min(VMAX, T - first);
                const auto& tile = expert_tiles_[il][first / VMAX];
                const float* mixed = v_mixed_ + first * SM;
                if (rows > 1 && L.gate_inp.type == WType::F32 && SRL == N_EXPERT && !std::getenv("Q4D_NO_GATE_ROUTER"))
                    gate_router(L.gate_inp, mixed, SM, v_rl_, v_ids_, v_rw_, rows, VMAX, UMAX, u_ids_, u_map_, u_w_, st_);   // 门控 + 路由 + 并集一个 kernel
                else {
                    { GemvArgs a; a.w = L.gate_inp; a.x = mixed; a.y = v_rl_; gemv_rows(a, rows, SM, SRL, st_); }
                    router_union(v_rl_, v_ids_, v_rw_, rows, VMAX, UMAX, u_ids_, u_map_, u_w_, st_);   // 路由 + 并集一个 kernel
                }
                run2(tile.gu[rows], rows);
                if (std::getenv("Q4D_DBG_EXPERT_TWICE")) run2(tile.gu[rows], rows);   // 调试：第二遍权重已在 L2，测 L2 命中时的上限（结果幂等）
                if (!tile.down[rows].plan.fuse_swiglu) swiglu(u_ge_, u_ue_, u_he_, (UMAX + 1) * VMAX * FF_EXP, st_, u_qhe_);
                run2(tile.down[rows], rows);
                if (std::getenv("Q4D_DBG_EXPERT_TWICE")) run2(tile.down[rows], rows);
                {   // MoE 汇总直接按 umap 读并集输出（省掉 moe_gather）
                    HcRows rm = rc; rm.n = rows; rm.umap = u_map_; rm.yd = u_yd_; rm.vmax = VMAX;
                    hc_combine_ss(v_R_ + first * SR, nullptr, v_ye_, v_shg_, v_v_ + first * SV, SS(first, 2 * il + 2),
                                  il + 1 < N_LAYER ? w_.L[il + 1].hc_attn.norm : w_.hc_head.norm, v_xw_ + first * SR, st_, rm);
                }
            }
        }
    }
    Q4D_CK(cudaMemcpyAsync(d_vhrow_, v_R_, (size_t) T * SR * 4, cudaMemcpyDeviceToDevice, st_));
    hc_mix_v(w_.hc_head, true, 2 * N_LAYER, T);
    if (!gemv2_head_q6k(jv_head_, T, st_)) verify_dense(jv_head_, T, st_);
    argmax_rows(v_logits_, N_VOCAB, N_VOCAB, T, v_tok_, v_tv_, v_ti_, st_);   // T 行一次发射（tv/ti 行距 256，同原布局）
    if (!dev_mode_) Q4D_CK(cudaMemcpyAsync(h_vtok_, v_tok_, (size_t) T * 4, cudaMemcpyDeviceToHost, st_));
}

void Decoder::verify(const int32_t* tokens, int T, int32_t* out_tok) {
    if (T < 1 || T > verify_rows_) { std::fprintf(stderr, "q4d: verify T=%d out of range\n", T); std::abort(); }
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

void Decoder::commit_gdn_deep(int rows, const int32_t* device_a, int host_a, cudaStream_t st) {
    GdnStateLayers layers{};
    int count = 0;
    for (int il = 0; il < N_LAYER; ++il) {
        if (!is_qsa(il)) layers.state[count++] = d_S_[il];
    }
    gdn_deep_commit(layers, count, recur_slot_dev(), device_a, host_a, rows, st);
}

void Decoder::commit(int a) {
    if (a < 0 || a >= vT_) { std::fprintf(stderr, "q4d: commit a=%d out of range (T=%d)\n", a, vT_); std::abort(); }
    recur_slot_ = (recur_slot_ + a + 1) % (vT_ > VMAX ? DEEP_SLOTS : RECUR_SLOTS);
    for (int r = 0; r <= a; ++r) hist_.push_back(vtok_[r]);
    n_tail_ += a + 1;
    const int32_t pn[3] = {n_base_ + n_tail_, n_tail_, recur_slot_};
    Q4D_CK(cudaMemcpyAsync(d_posn_, pn, sizeof pn, cudaMemcpyHostToDevice, st_));
    if (vT_ > VMAX && gdn_deep_enabled()) commit_gdn_deep(vT_, nullptr, a, st_);
    vT_ = 0;
    Q4D_CK(cudaStreamSynchronize(st_));
}

}  // namespace q4d
