#pragma once
// M1：单 token decode（T=1）。llama.cpp 持有规范状态；本引擎在 attach() 时拷贝 GDN/conv/PLE 状态，
// KV 的已有部分原地只读，新 token 的 K/V 写进自己的 tail 缓冲。
#include "model.hpp"
#include "gemv.hpp"
#include "kv_cache.cuh"
#include "spec_kernels.cuh"
#include <functional>
#include <map>
#include <string>
#include <vector>

struct llama_context;

namespace q4d {

class Decoder {
public:
    Decoder(const ModelW& w, int max_tail = 4096, int verify_rows = VMAX_DEEP);
    ~Decoder();
    int verify_rows() const { return verify_rows_; }

    // 从 llama.cpp 的 context 拷贝/引用状态。n_past = 已预填充的 token 数；hist = 全部历史 token（PLE 用）
    void attach(llama_context* ctx, int n_past, const std::vector<int32_t>& hist, bool cache_base = true);

    // 服务端用：attach 时 base 取 floor(n_past / q) * q，其余提示 token 的 KV / 索引器行拷进自己的 tail（两边行格式相同，数值不变）。
    // 同一 base 内换提示长度不会让已捕获的 graph 失效。q 须是 KPOOL 的倍数且 < max_tail；0 = 原行为（base = n_past）。
    void set_base_quantum(int q);

    // 前向一个 token，返回 argmax；logits 留在设备 logits() 里
    int32_t step(int32_t token);
    const float* logits_dev() const { return d_logits_; }
    const float* h_dev() const { return d_hlast_; }   // 最近一步最后一层的残差 h_nextn（4×2048）

    // 调试：每个阶段结束后回调（名字与 llama.cpp 的 cb 名一致，带 "-il" 后缀）
    std::function<void(const std::string& name, const float* dev, int n)> on_tensor;
    // 调试：在指定位置用外部数据覆盖设备张量（逐层 teacher forcing）。返回 true 表示已覆盖
    std::function<bool(const std::string& name, float* dev, int n)> on_inject;

    int pos() const { return n_base_ + n_tail_; }

    // ---- M3：T 行验证（1..verify_rows）。tokens 依次放在 pos()、pos()+1、…；返回每行 argmax（out_tok[r]），
    // 每行最后一层残差在 hrow_dev(r)。不改变已提交状态，直到 commit(a)：接受前 a+1 行（a ≤ T-1）。
    static constexpr int VMAX = RECUR_SLOTS - 1;
    void verify(const int32_t* tokens, int T, int32_t* out_tok);
    void commit(int a);
    const float* verify_logits_dev(int r) const { return v_logits_ + (size_t)r * N_VOCAB; }
    const float* hrow_dev(int r) const { return d_vhrow_ + (size_t) r * HC * N_EMBD; }
    // Raw committed buffers for the host-driven bitwise verification check.
    const float* gdn_state_dev(int il) const { return d_S_[il] + recur_slot_ * GDN_STATE_SIZE; }
    const float* gdn_history_dev(int il) const { return d_cs_[il] + recur_slot_ * GDN_CONV_HISTORY_SIZE; }

private:
    friend class SpecLoop;
    // GPU 常驻循环（SpecLoop 捕获时打开）：verify 的嵌入由设备端 token 生成，结果不拷回主机
    bool dev_mode_ = false;
    const int32_t* d_vtok_in_ = nullptr;
    const uint8_t* tok_embd_dev_ = nullptr; size_t tok_row_bytes_ = 0;
    PleParams ple_dev_;
    int32_t* d_hist_ = nullptr;
    void layer(int il);
    void forward();   // 一步前向（可被 CUDA graph 捕获）
    int32_t* recur_slot_dev() const { return d_posn_ + 2; }
    // ---- M3 验证路径
    void alloc_verify();
    std::vector<void*> verify_allocations_;
    void verify_forward(int T);
    void commit_gdn_deep(int rows, const int32_t* device_a, int host_a, cudaStream_t st);
    void hc_mix_v(const HcW& hw, bool head, int slot, int T);
    int vT_ = 0;                                     // 最近一次 verify 的 T
    std::vector<int32_t> vtok_;                      // 最近一次 verify 的 token
    cudaGraphExec_t vgraph_[VMAX_DEEP + 1] = {};
    // 每行缓冲（行距固定，row r = base + r*stride）
    float *v_R_, *v_xw_, *v_P_, *v_v_, *v_mixed_, *v_ss_, *v_qkvz_, *v_ba_, *v_c_, *v_beta_, *v_g_, *v_o_, *v_on_;
    float *v_qg_, *v_k_, *v_vv_, *v_kraw_, *v_qraw_, *v_qi_, *v_score_, *v_qn_, *v_agate_, *v_y_, *v_rl_, *v_rw_;
    float *v_ge_, *v_ue_, *v_he_, *v_ye_, *v_shg_, *v_x0_, *v_pemb_, *v_pkey_, *v_pval_, *v_logits_, *v_tv_;
    int32_t *v_ids_, *v_cells_, *v_ncells_, *v_ti_, *v_tok_;
    Q8_1Block *v_qmixed_, *v_qon_, *v_qo_, *v_qhe_;
    float* d_vhrow_ = nullptr;
    float *h_vx0_ = nullptr, *h_vpemb_ = nullptr; int32_t* h_vtok_ = nullptr;   // pinned
    struct Batch { std::vector<GemvArgs> h; GemvArgs* d = nullptr; int max_rows = 0; int smem = 0; };
    void make_batch(Batch& b, std::vector<GemvArgs> jobs);
    void run(const Batch& b);
    void build_batches();
    Batch b_attn_[N_LAYER], b_ffn_gu_[N_LAYER], b_ffn_down_[N_LAYER];
    // M2：int8 GEMV（gemv2，Codex 版）路径
    struct Batch2 { std::vector<Gemv2Args> h; Gemv2Args* d = nullptr; int total = 0; ExpertGemvPlan plan; };
    void make_batch2(Batch2& b, std::vector<Gemv2Args> jobs);
    void run2(const Batch2& b, int tokens = 1, const DeepExpertTasks* tasks = nullptr);
    Batch2 b2_attn_[N_LAYER], b2_gu_[N_LAYER], b2_down_[N_LAYER];
    Gemv2Args j2_out_[N_LAYER], j2_head_;
    // M3 verify 批量表：稠密投影/输出投影/LM head 按 T 列；专家按行
    Batch2 bv_attn_[N_LAYER];
    // One union workspace, reused by consecutive four-row tiles (shallow / Q4D_DEEP_CHUNK_OLD=1).
    struct ExpertTile { Batch2 gu[VMAX + 1], down[VMAX + 1]; };
    std::vector<ExpertTile> expert_tiles_[N_LAYER];
    // P4: single-tile expert tables for deep verify (T = VMAX+1..VMAX_DEEP), with vmax = T, umax = T*TOPK.
    Batch2 deep_gu_[N_LAYER][VMAX_DEEP + 1], deep_down_[N_LAYER][VMAX_DEEP + 1];
    Batch2 bv_attn_tail_[N_LAYER];  // rows starting at 8 (Q4D_DEEP_CHUNK_OLD=1)
    // MoE 并集：槽 u（0..UMAX-1 路由专家，UMAX = 共享专家），每槽 VMAX 列
    static constexpr int UMAX = VMAX * TOPK;
    float *u_ge_ = nullptr, *u_ue_ = nullptr, *u_he_ = nullptr, *u_yd_ = nullptr, *u_w_ = nullptr;
    Q8_1Block* u_qhe_ = nullptr; int32_t *u_ids_ = nullptr, *u_map_ = nullptr;
    DeepExpertTasks* u_tasks_ = nullptr;
    Gemv2Args jv_out_[N_LAYER], jv_head_;
    Q8_1Block *qx_mixed_ = nullptr, *qx_on_ = nullptr, *qx_o_ = nullptr, *qx_he_ = nullptr;
    void hc_mix(const HcW& hw, bool head, int slot, int il);
    float* ss(int slot) { return d_ss_ + slot * 32; }
    void emit(const std::string& name, const float* d, int n);
    void host_embed(int32_t token, std::vector<float>& x0, std::vector<float>& ple_emb);

    const ModelW& w_;
    cudaStream_t st_ = nullptr;
    int max_tail_, verify_rows_;
    // Five or fourteen contiguous snapshots per allocation. The host mirror selects
    // the direct pointers for the ordinary T=1 graph.
    float* d_S_[N_LAYER] = {};
    float* d_cs_[N_LAYER] = {};
    float* d_ple_hist_ = nullptr;
    int recur_slot_ = 0;
    const uint16_t* kv_k_[N_LAYER] = {};   // llama.cpp KV（只读）
    const uint16_t* kv_v_[N_LAYER] = {};
    KvPoolCache kv_cache_[N_LAYER] = {};
    int base_quantum_ = 0;
    uint64_t base_generation_ = 0;  // also invalidates base pointers captured by SpecLoop
    bool kv_stats_ = false;
    void report_kv_stats();
    void attend(int il, const float* qn, int* cells, const int* counts, const float* gate,
                float* out, float* pregate, Q8_1Block* quant, int rows);
    uint16_t* tail_k_[N_LAYER] = {};
    uint16_t* tail_v_[N_LAYER] = {};
    const uint16_t* idx_base_[N_LAYER] = {};   // llama.cpp 索引器缓存（只读）
    uint16_t* pool_c_[N_LAYER] = {};   // base 池化键紧凑副本（[npb_][128] f16）
    int npb_ = 0, pool_cap_ = 0;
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
    int32_t* d_posn_ = nullptr;                 // [pos, n_tail, committed recurrent slot]
    float* d_hlast_ = nullptr;
    float* d_P_ = nullptr;                      // HC 降维按路部分和 [4][260]
    float* d_ss_ = nullptr;                     // HC 平方和分片：[81 个 HC_MIX][4 路][8 片]
    float *h_x0_ = nullptr, *h_pemb_ = nullptr; // pinned 输入
    int32_t* h_tok_ = nullptr;                  // pinned 输出
    cudaGraphExec_t gexec_[DEEP_SLOTS] = {};
};

}  // namespace q4d
