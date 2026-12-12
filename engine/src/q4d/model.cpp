#include "model.hpp"

#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <functional>
#include "llama.h"
#include "llama-model.h"
#include "ggml.h"
#include "ggml-cpu.h"

namespace q4d {

namespace {
struct Index {
    std::unordered_map<std::string, const ggml_tensor*> by_name;
    std::vector<std::string> missing;
    std::vector<std::string> bad;   // 类型或形状不符合引擎假设
    const ggml_tensor* get(const std::string& n, bool required = true) {
        auto it = by_name.find(n);
        if (it == by_name.end()) { if (required) missing.push_back(n); return nullptr; }
        return it->second;
    }
};

WView view(const ggml_tensor* t) {
    WView v;
    if (!t) return v;
    v.p = (const uint8_t*) t->data;
    v.type = (WType) t->type;
    v.in = (int32_t) t->ne[0];
    v.out = (int32_t) t->ne[1];
    v.n_mat = (int32_t) t->ne[2];
    v.row_bytes = t->nb[1];
    v.mat_bytes = t->nb[2];
    return v;
}
const float* f32(const ggml_tensor* t) { return t ? (const float*) t->data : nullptr; }

// 设备 GEMV（gemv.cuh row_dot 等）只实现了这些类型；其他类型会被静默当成 0，所以加载时就拒绝
bool view_type_ok(ggml_type t) {
    switch (t) {
    case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16: case GGML_TYPE_Q8_0:
    case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: return true;
    default: return false;
    }
}
}  // namespace

void load_model_views(const llama_model* m, ModelW& w) {
    Index ix;
    for (auto& [n, t] : m->tensors_by_name) ix.by_name[n] = t;
    auto B = [](int il, const char* s) { return "blk." + std::to_string(il) + "." + s; };
    // 取张量并检查类型：V 给 GEMV 用，F 必须是 F32（引擎直接按 float* 读）
    auto V = [&](const std::string& n) {
        const ggml_tensor* t = ix.get(n);
        if (t && !view_type_ok(t->type)) ix.bad.push_back(n + ": unsupported type " + ggml_type_name(t->type));
        return view(t);
    };
    auto F = [&](const std::string& n) {
        const ggml_tensor* t = ix.get(n);
        if (t && t->type != GGML_TYPE_F32) ix.bad.push_back(n + ": expected f32, got " + ggml_type_name(t->type));
        return f32(t);
    };
    auto shape = [&](const std::string& n, const WView& v, int64_t in, int64_t out, int64_t n_mat) {
        if (v.valid() && (v.in != in || v.out != out || v.n_mat != n_mat))
            ix.bad.push_back(n + ": shape [" + std::to_string(v.in) + ", " + std::to_string(v.out) + ", " + std::to_string(v.n_mat) +
                             "], expected [" + std::to_string(in) + ", " + std::to_string(out) + ", " + std::to_string(n_mat) + "]");
    };
    if (m->hparams.n_embd != (uint32_t) N_EMBD)
        ix.bad.push_back("hparams.n_embd = " + std::to_string(m->hparams.n_embd) + ", engine is built for " + std::to_string(N_EMBD));
    for (int il = 0; il < N_LAYER; ++il) {
        LayerW& L = w.L[il];
        L.hc_attn.norm = F(B(il, "hc_attn_norm.weight"));
        L.hc_attn.down_inject = V(B(il, "hc_attn_down_inject.weight"));
        L.hc_attn.up = V(B(il, "hc_attn_up.weight"));
        L.hc_ffn.norm = F(B(il, "hc_ffn_norm.weight"));
        L.hc_ffn.down_inject = V(B(il, "hc_ffn_down_inject.weight"));
        L.hc_ffn.up = V(B(il, "hc_ffn_up.weight"));
        if (!is_qsa(il)) {
            L.qkv_gate = V(B(il, "attn_qkv_gate.weight"));
            L.beta_alpha = V(B(il, "ssm_beta_alpha.weight"));
            L.ssm_out = V(B(il, "ssm_out.weight"));
            L.ssm_conv1d = F(B(il, "ssm_conv1d.weight"));
            L.ssm_a = F(B(il, "ssm_a"));
            L.ssm_dt = F(B(il, "ssm_dt.bias"));
            L.ssm_norm = F(B(il, "ssm_norm.weight"));
        } else {
            L.attn_q = V(B(il, "attn_q.weight"));
            L.attn_k = V(B(il, "attn_k.weight"));
            L.attn_v = V(B(il, "attn_v.weight"));
            L.attn_out = V(B(il, "attn_output.weight"));
            L.q_norm = F(B(il, "attn_q_norm.weight"));
            L.k_norm = F(B(il, "attn_k_norm.weight"));
            L.idx_q = V(B(il, "indexer.q_proj.weight"));
            L.idx_k = V(B(il, "indexer.k_proj.weight"));
            L.idx_q_norm = F(B(il, "indexer.q_norm.weight"));
            L.idx_k_norm = F(B(il, "indexer.k_norm.weight"));
        }
        L.gate_inp = V(B(il, "ffn_gate_inp.weight"));
        L.gate_exps = V(B(il, "ffn_gate_exps.weight"));
        L.up_exps = V(B(il, "ffn_up_exps.weight"));
        L.down_exps = V(B(il, "ffn_down_exps.weight"));
        L.gate_sh = V(B(il, "ffn_gate_shexp.weight"));
        L.up_sh = V(B(il, "ffn_up_shexp.weight"));
        L.down_sh = V(B(il, "ffn_down_shexp.weight"));
        L.gate_inp_sh = V(B(il, "ffn_gate_inp_shexp.weight"));
        if (L.gate_inp_sh.valid() && L.gate_inp_sh.out == 0) L.gate_inp_sh.out = 1;   // 1-D [2048] -> 1 行
        if (L.gate_inp_sh.valid()) { L.gate_inp_sh.out = 1; L.gate_inp_sh.row_bytes = (size_t) L.gate_inp_sh.in * 4; }
        if (il == 1) {
            L.ple_key = V(B(il, "ple_key.weight"));
            L.ple_value = V(B(il, "ple_value.weight"));
            L.ple_norm_key = F(B(il, "ple_norm_key.weight"));
            L.ple_norm_query = F(B(il, "ple_norm_query.weight"));
            L.ple_norm_conv = F(B(il, "ple_norm_conv.weight"));
            const ggml_tensor* c = ix.get(B(il, "ple_conv1d.weight"));
            L.ple_conv1d = c ? (const uint16_t*) c->data : nullptr;
        }
    }
    // MTP：只有加载模型时打开 load_mtp 才在
    if (ix.by_name.count("blk.40.nextn.eh_proj.weight")) {
        MtpW& M = w.mtp; LayerW& L = M.L; const int il = 40;
        L.hc_attn.norm = F(B(il, "hc_attn_norm.weight"));
        L.hc_attn.down_inject = V(B(il, "hc_attn_down_inject.weight"));
        L.hc_attn.up = V(B(il, "hc_attn_up.weight"));
        L.hc_ffn.norm = F(B(il, "hc_ffn_norm.weight"));
        L.hc_ffn.down_inject = V(B(il, "hc_ffn_down_inject.weight"));
        L.hc_ffn.up = V(B(il, "hc_ffn_up.weight"));
        L.attn_q = V(B(il, "attn_q.weight")); L.attn_k = V(B(il, "attn_k.weight"));
        L.attn_v = V(B(il, "attn_v.weight")); L.attn_out = V(B(il, "attn_output.weight"));
        L.q_norm = F(B(il, "attn_q_norm.weight")); L.k_norm = F(B(il, "attn_k_norm.weight"));
        L.idx_q = V(B(il, "indexer.q_proj.weight")); L.idx_k = V(B(il, "indexer.k_proj.weight"));
        L.idx_q_norm = F(B(il, "indexer.q_norm.weight")); L.idx_k_norm = F(B(il, "indexer.k_norm.weight"));
        L.gate_inp = V(B(il, "ffn_gate_inp.weight"));
        L.gate_exps = V(B(il, "ffn_gate_exps.weight")); L.up_exps = V(B(il, "ffn_up_exps.weight"));
        L.down_exps = V(B(il, "ffn_down_exps.weight"));
        L.gate_sh = V(B(il, "ffn_gate_shexp.weight")); L.up_sh = V(B(il, "ffn_up_shexp.weight"));
        L.down_sh = V(B(il, "ffn_down_shexp.weight"));
        L.gate_inp_sh = V(B(il, "ffn_gate_inp_shexp.weight"));
        L.gate_inp_sh.out = 1; L.gate_inp_sh.row_bytes = (size_t) L.gate_inp_sh.in * 4;
        M.eh_proj = V(B(il, "nextn.eh_proj.weight"));
        M.enorm = F(B(il, "nextn.enorm.weight")); M.hnorm = F(B(il, "nextn.hnorm.weight"));
        M.head_norm = F(B(il, "nextn.hc_head_norm.weight"));
        M.head_down = V(B(il, "nextn.hc_head_down.weight")); M.head_up = V(B(il, "nextn.hc_head_up.weight"));
        M.loaded = true;
    }
    w.hc_head.norm = F("output_hc_norm.weight");
    w.hc_head.down = V("output_hc_down.weight");
    w.hc_head.up = V("output_hc_up.weight");
    w.output = V("output.weight");
    w.tok_embd = ix.get("token_embd.weight");
    w.ple_table = ix.get("per_layer_token_embd.weight");
    // 形状：引擎的常量（common.hpp）写死了这些维度
    for (int il = 0; il <= N_LAYER; ++il) {
        if (il == N_LAYER && !w.mtp.loaded) break;
        const LayerW& L = il < N_LAYER ? w.L[il] : w.mtp.L;
        shape(B(il, "ffn_gate_exps.weight"), L.gate_exps, N_EMBD, FF_EXP, N_EXPERT);
        shape(B(il, "ffn_up_exps.weight"), L.up_exps, N_EMBD, FF_EXP, N_EXPERT);
        shape(B(il, "ffn_down_exps.weight"), L.down_exps, FF_EXP, N_EMBD, N_EXPERT);
    }
    shape("output.weight", w.output, N_EMBD, N_VOCAB, 1);
    if (w.tok_embd && (w.tok_embd->ne[0] != N_EMBD || w.tok_embd->ne[1] != N_VOCAB))
        ix.bad.push_back("token_embd.weight: shape [" + std::to_string(w.tok_embd->ne[0]) + ", " + std::to_string(w.tok_embd->ne[1]) +
                         "], expected [" + std::to_string(N_EMBD) + ", " + std::to_string(N_VOCAB) + "]");
    if (!ix.missing.empty() || !ix.bad.empty()) {
        for (auto& n : ix.missing) std::fprintf(stderr, "q4d: missing tensor %s\n", n.c_str());
        for (auto& n : ix.bad) std::fprintf(stderr, "q4d: %s\n", n.c_str());
        std::fprintf(stderr, "q4d: this engine only supports the Qwen4-35B-A3B UD-Q4_K_XL GGUF layout (see README)\n");
        std::abort();
    }
    const auto& hp = m->hparams;
    for (int i = 0; i < 3; ++i) w.ple_mult[i] = hp.ple_layer_multipliers[i];
    for (uint32_t h = 0; h < hp.ple_n_heads; ++h) {
        w.ple_vocab.push_back((uint32_t) hp.ple_head_vocab_sizes[h]);
        w.ple_offset.push_back((uint32_t) hp.ple_head_offsets[h]);
    }
    w.ple_eos = (int32_t) hp.ple_eos_token_id;
    if (m->per_layer_tok_embd_s) w.ple_scale = m->per_layer_tok_embd_scale;
}

void cpu_row_to_float(const ggml_tensor* t, int64_t row, float* out) {
    const auto* tr = ggml_get_type_traits(t->type);
    const uint8_t* src = (const uint8_t*) t->data + row * t->nb[1];
    if (t->type == GGML_TYPE_F32) { std::memcpy(out, src, t->ne[0] * 4); return; }
    tr->to_float(src, out, t->ne[0]);
}

}  // namespace q4d
