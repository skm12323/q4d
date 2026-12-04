#pragma once
// MTP 草稿层（blk.40）：位置 p 处理 (x_p, h_{p-1})，KV 写在 p。语义见 docs/MODEL-SEMANTICS.md 与 llama.cpp graph_mtp：
//   X[s] = [rmsnorm(emb(x))*enorm, rmsnorm(h[s])*hnorm[s]] -> R[s] = eh_proj·X[s]
//   QSA 层（自有 KV + 索引器缓存）+ MoE，与主干同结构 -> 残差 R（下一步草稿的 h）
//   头：HC_MIX(R, nextn.hc_head_*) -> output·mixed -> argmax
// 权重是 Q5_K，走通用 FP32 GEMV。
#include "model.hpp"
#include <string>
#include <vector>

namespace q4d {

class Mtp {
public:
    Mtp(const ModelW& w, int max_ctx = 16384);
    ~Mtp();
    // 一步：token 与 h（设备指针，8192 floats）-> 残差写入 r_dev()；with_head 时返回 argmax 草稿
    int32_t step(int32_t token, const float* h_dev, bool with_head);
    const float* r_dev() const { return d_R_; }
    void set_pos(int pos);   // 回退/设定下一步的位置（KV 写入位置）
    int pos() const { return pos_; }

private:
    void forward(bool with_head);
    void hc_mix(const HcW& hw, bool head, int slot);
    const ModelW& w_;
    const MtpW& m_;
    int max_ctx_;
    int pos_ = 0;
    cudaStream_t st_ = nullptr;
    cudaGraphExec_t g_head_ = nullptr, g_nohead_ = nullptr;
    uint16_t *kv_k_ = nullptr, *kv_v_ = nullptr, *idx_ = nullptr;
    int32_t* d_posn_ = nullptr;
    float *h_e_ = nullptr; int32_t* h_tok_ = nullptr;           // pinned
    float *d_e_, *d_h_, *d_X_, *d_R_, *d_xw_, *d_xn_, *d_ss_, *d_v_, *d_lo_, *d_gate_, *d_mixed_, *d_y_;
    float *d_qg_, *d_k_, *d_vv_, *d_kraw_, *d_qraw_, *d_qi_, *d_score_, *d_qn_, *d_agate_, *d_o_;
    float *d_rl_, *d_rw_, *d_ge_, *d_ue_, *d_he_, *d_ye_, *d_shg_, *d_logits_, *d_tv_;
    int32_t *d_ids_, *d_cells_, *d_ncells_, *d_ti_, *d_tok_;
};

}  // namespace q4d
