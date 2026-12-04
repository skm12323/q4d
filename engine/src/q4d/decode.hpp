#pragma once
// M1：单 token decode（T=1）。llama.cpp 持有规范状态；本引擎在 attach() 时拷贝 GDN/conv/PLE 状态，
// KV 的已有部分原地只读，新 token 的 K/V 写进自己的 tail 缓冲。
#include "model.hpp"
#include "gemv.hpp"
#include <functional>
#include <map>
#include <string>
#include <vector>

struct llama_context;

namespace q4d {

class Decoder {
public:
    Decoder(const ModelW& w, int max_tail = 4096);
    ~Decoder();

    // 从 llama.cpp 的 context 拷贝/引用状态。n_past = 已预填充的 token 数；hist = 全部历史 token（PLE 用）
    void attach(llama_context* ctx, int n_past, const std::vector<int32_t>& hist);

    // 前向一个 token，返回 argmax；logits 留在设备 logits() 里
    int32_t step(int32_t token);
    const float* logits_dev() const { return d_logits_; }
    const float* h_dev() const { return d_hlast_; }   // 最近一步最后一层的残差 h_nextn（4×2048）

    // 调试：每个阶段结束后回调（名字与 llama.cpp 的 cb 名一致，带 "-il" 后缀）
    std::function<void(const std::string& name, const float* dev, int n)> on_tensor;
    // 调试：在指定位置用外部数据覆盖设备张量（逐层 teacher forcing）。返回 true 表示已覆盖
    std::function<bool(const std::string& name, float* dev, int n)> on_inject;

    int pos() const { return n_base_ + n_tail_; }

private:
    void layer(int il);
    void forward();   // 一步前向（可被 CUDA graph 捕获）
    struct Batch { std::vector<GemvArgs> h; GemvArgs* d = nullptr; int max_rows = 0; int smem = 0; };
    void make_batch(Batch& b, std::vector<GemvArgs> jobs);
    void run(const Batch& b);
    void build_batches();
    Batch b_attn_[N_LAYER], b_ffn_gu_[N_LAYER], b_ffn_down_[N_LAYER];
    // M2：int8 GEMV（gemv2，Codex 版）路径
    struct Batch2 { std::vector<Gemv2Args> h; Gemv2Args* d = nullptr; int total = 0; };
    void make_batch2(Batch2& b, std::vector<Gemv2Args> jobs);
    void run2(const Batch2& b);
    Batch2 b2_attn_[N_LAYER], b2_gu_[N_LAYER], b2_down_[N_LAYER];
    Gemv2Args j2_out_[N_LAYER], j2_head_;
    Q8_1Block *qx_mixed_ = nullptr, *qx_on_ = nullptr, *qx_o_ = nullptr, *qx_he_ = nullptr;
    void hc_mix(const HcW& hw, bool head, int slot, int il);
    float* ss(int slot) { return d_ss_ + slot * 32; }
    void emit(const std::string& name, const float* d, int n);
    void host_embed(int32_t token, std::vector<float>& x0, std::vector<float>& ple_emb);

    const ModelW& w_;
    cudaStream_t st_ = nullptr;
    int max_tail_;
    // 状态
    float* d_S_[N_LAYER] = {};       // GDN state
    float* d_cs_[N_LAYER] = {};      // GDN conv 历史 [8192][3]
    float* d_ple_hist_ = nullptr;    // PLE conv 历史 [8192][9]
    const uint16_t* kv_k_[N_LAYER] = {};   // llama.cpp KV（只读）
    const uint16_t* kv_v_[N_LAYER] = {};
    uint16_t* tail_k_[N_LAYER] = {};
    uint16_t* tail_v_[N_LAYER] = {};
    const uint16_t* idx_base_[N_LAYER] = {};   // llama.cpp 索引器缓存（只读）
    uint16_t* idx_tail_[N_LAYER] = {};
    float *d_kraw_, *d_qraw_, *d_qi_, *d_score_;
    int32_t *d_cells_, *d_ncells_;
    int n_base_ = 0, n_tail_ = 0;
    std::vector<int32_t> hist_;
    // 激活
    float *d_R_, *d_xn_, *d_v_, *d_lo_, *d_inj_, *d_gate_, *d_mixed_, *d_y_;
    float *d_qkvz_, *d_ba_, *d_c_, *d_beta_, *d_g_, *d_o_, *d_on_;
    float *d_qg_, *d_k_, *d_vv_, *d_qn_, *d_agate_;
    float *d_rl_, *d_ge_, *d_ue_, *d_he_, *d_ye_, *d_gs_, *d_us_, *d_hs_, *d_ys_, *d_shg_;
    int32_t* d_ids_; float* d_rw_;
    float *d_x0_, *d_pemb_, *d_pkey_, *d_pval_;
    float* d_logits_; float* d_tv_; int32_t *d_ti_, *d_tok_;
    int32_t* d_posn_ = nullptr;                 // [pos, n_tail]
    float* d_hlast_ = nullptr;
    float* d_P_ = nullptr;                      // HC 降维按路部分和 [4][260]
    float* d_ss_ = nullptr;                     // HC 平方和分片：[81 个 HC_MIX][4 路][8 片]
    float *h_x0_ = nullptr, *h_pemb_ = nullptr; // pinned 输入
    int32_t* h_tok_ = nullptr;                  // pinned 输出
    cudaGraphExec_t gexec_ = nullptr;
};

}  // namespace q4d
