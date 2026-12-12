#pragma once
// MTP 草稿层（blk.40）：位置 p 处理 (x_p, h_{p-1})，KV 写在 p。语义见 docs/MODEL-SEMANTICS.md 与 llama.cpp graph_mtp：
//   X[s] = [rmsnorm(emb(x))*enorm, rmsnorm(h[s])*hnorm[s]] -> R[s] = eh_proj·X[s]
//   QSA 层（自有 KV + 索引器缓存）+ MoE，与主干同结构 -> 残差 R（下一步草稿的 h）
//   头：HC_MIX(R, nextn.hc_head_*) -> output·mixed -> argmax
// 投影与专家走 int8 gemv2（激活 q8_1）；HC 小矩阵与 gate_inp 仍走 FP32 GEMV。
// 可选草稿子词表：头只算子词表的行（打包的 Q6_K），argmax 后映射回词表 id。草稿只影响接受率，不影响输出正确性。
#include "model.hpp"
#include "gemv.hpp"
#include <memory>
#include <string>
#include <vector>

namespace q4d {

struct HcRows;

class Mtp {
public:
    Mtp(const ModelW& w, int max_ctx = 16384);
    ~Mtp();
    // 一步：token 与 h（设备指针，8192 floats）-> 残差写入 r_dev()；with_head 时返回 argmax 草稿
    int32_t step(int32_t token, const float* h_dev, bool with_head);
    const float* r_dev() const { return d_R_; }
    void set_pos(int pos);   // 回退/设定下一步的位置（KV 写入位置）
    // 提示补算：从 pos() 起 rows 个位置只写 KV（toks 在主机，h_dev 为各位置的 h_{p-1}，行距 HC*N_EMBD）；预填充时逐块调用
    void prefill(const int32_t* toks, const float* h_dev, int rows);
    int pos() const { return pos_; }
    // 草稿子词表（升序 token id）；须在第一次 step(with_head) 之前调用。空 = 全词表
    void set_subvocab(const std::vector<int32_t>& ids);
    int vocab_size() const { return n_head_; }

private:
    friend class SpecLoop;
    // GPU 常驻循环：输入 token / h 来自设备指针，草稿 token 写到设备
    bool dev_mode_ = false;
    const uint8_t* tok_embd_dev_ = nullptr; size_t tok_row_bytes_ = 0;
    const int32_t* dev_tok_in_ = nullptr; const float* dev_h_in_ = nullptr; int32_t* dev_tok_out_ = nullptr;
    float* dev_prob_out_ = nullptr;   // 非空时写草稿 top-1 概率（测量用）
    int32_t* dev_top3_out_ = nullptr; // 非空时写草稿 MTP 前 3 名 token（#2 树形验证阶段 0 统计，Q4D_TREE_SIM）
    void forward(bool with_head);
    void forward_head(const float* xw, const float* ss);
    bool hc_mix(const HcW& hw, int slot);   // 返回 true 表示 q_mix_ 已由 up_mix 写好
    bool hc_mix(const WView& dn, const WView& up, const float* xw, const float* ss,
                float* P, float* v, float* mixed, Q8_1Block* qm, const HcRows& ro);
    void alloc_merge();
    void forward_merge(int rows, const int32_t* draft, const int32_t* next, const float* h);
    void prefix_kv(int rows, const float* h);
    float* h_pe_ = nullptr;   // pinned：提示补算的嵌入（双缓冲）
    struct MergeBuffers;
    std::unique_ptr<MergeBuffers> merge_;
    const ModelW& w_;
    MtpW m_;   // 值拷贝：HC 矩阵在构造时换成 Q8_0 版本（P3a）
    int max_ctx_;
    int pos_ = 0;
    cudaStream_t st_ = nullptr;
    cudaGraphExec_t g_head_ = nullptr, g_nohead_ = nullptr;
    uint16_t *kv_k_ = nullptr, *kv_v_ = nullptr, *idx_ = nullptr;
    int32_t* d_posn_ = nullptr;
    float *h_e_ = nullptr; int32_t* h_tok_ = nullptr;           // pinned
    float *d_e_, *d_h_, *d_X_, *d_R_, *d_xw_, *d_xn_, *d_ss_, *d_v_, *d_lo_, *d_gate_, *d_mixed_, *d_y_, *d_P_ = nullptr;
    float *d_qg_, *d_k_, *d_vv_, *d_kraw_, *d_qraw_, *d_qi_, *d_score_, *d_qn_, *d_agate_, *d_o_;
    float *d_rl_, *d_rw_, *d_ge_, *d_ue_, *d_he_, *d_ye_, *d_shg_, *d_logits_, *d_tv_, *d_ts_ = nullptr;
    int32_t *d_ids_, *d_cells_, *d_ncells_, *d_ti_, *d_tok_;
    // gemv2
    struct B2 { Gemv2Args* d = nullptr; int n = 0; int total = 0; ExpertGemvPlan plan; };
    B2 make_b2(std::vector<Gemv2Args> jobs);
    void run_b2(const B2& b, int tokens);
    void build_batches();
    B2 b_eh_, b_attn_, b_out_, b_gu_, b_down_, b_head_;
    Q8_1Block *q_X_ = nullptr, *q_mix_ = nullptr, *q_o_ = nullptr, *q_he_ = nullptr;
    // 子词表头
    uint8_t* d_subw_ = nullptr; int32_t* d_subids_ = nullptr; int n_head_ = N_VOCAB;
};

}  // namespace q4d
