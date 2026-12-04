#pragma once
// 从 llama.cpp 已加载的模型里取出每个权重的设备视图（零拷贝），以及 CPU 上的 token_embd / PLE 表。
#include "common.hpp"
#include <string>
#include <vector>

struct llama_model;
struct ggml_tensor;

namespace q4d {

struct HcW { const float* norm = nullptr; WView down_inject, down, up; };   // 层内用 down_inject；head 用 down

struct LayerW {
    HcW hc_attn, hc_ffn;
    // GDN
    WView qkv_gate, beta_alpha, ssm_out;
    const float *ssm_conv1d = nullptr, *ssm_a = nullptr, *ssm_dt = nullptr, *ssm_norm = nullptr;
    // QSA
    WView attn_q, attn_k, attn_v, attn_out, idx_q, idx_k;
    const float *q_norm = nullptr, *k_norm = nullptr, *idx_q_norm = nullptr, *idx_k_norm = nullptr;
    // FFN
    WView gate_inp, gate_exps, up_exps, down_exps, gate_sh, up_sh, down_sh, gate_inp_sh;
    // PLE（只有第 1 层）
    WView ple_key, ple_value;
    const float *ple_norm_key = nullptr, *ple_norm_query = nullptr, *ple_norm_conv = nullptr;
    const uint16_t* ple_conv1d = nullptr;   // F16 [8192][4]
};

// MTP（blk.40）：一个 QSA 型层 + nextn 输入/输出部件，权重全是 Q5_K（索引器 BF16、norm F32）
struct MtpW {
    LayerW L;                         // hc_attn/hc_ffn、attn_q/k/v/out、q/k norm、indexer、ffn 全部同主干字段
    WView eh_proj, head_down, head_up;
    const float *enorm = nullptr, *hnorm = nullptr, *head_norm = nullptr;
    bool loaded = false;
};

struct ModelW {
    LayerW L[N_LAYER];
    HcW hc_head;
    WView output;
    const ggml_tensor* tok_embd = nullptr;    // CPU
    const ggml_tensor* ple_table = nullptr;   // CPU（per_layer_token_embd）
    // PLE 超参
    uint64_t ple_mult[3] = {0, 0, 0};
    std::vector<uint32_t> ple_vocab, ple_offset;
    int32_t ple_eos = 248044;
    float ple_scale = 1.f;   // per_layer_token_embd.scale（若存在）
    MtpW mtp;
};

// 失败时打印缺失的张量名并 abort
void load_model_views(const llama_model* m, ModelW& w);

// 在 CPU 上把 tensor 的第 row 行反量化成 float（用 ggml 的 type traits）
void cpu_row_to_float(const ggml_tensor* t, int64_t row, float* out);

}  // namespace q4d
