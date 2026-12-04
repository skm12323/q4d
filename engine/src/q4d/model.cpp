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
}  // namespace

void load_model_views(const llama_model* m, ModelW& w) {
    Index ix;
    for (auto& [n, t] : m->tensors_by_name) ix.by_name[n] = t;
    auto B = [](int il, const char* s) { return "blk." + std::to_string(il) + "." + s; };
    for (int il = 0; il < N_LAYER; ++il) {
        LayerW& L = w.L[il];
        L.hc_attn.norm = f32(ix.get(B(il, "hc_attn_norm.weight")));
        L.hc_attn.down_inject = view(ix.get(B(il, "hc_attn_down_inject.weight")));
        L.hc_attn.up = view(ix.get(B(il, "hc_attn_up.weight")));
        L.hc_ffn.norm = f32(ix.get(B(il, "hc_ffn_norm.weight")));
        L.hc_ffn.down_inject = view(ix.get(B(il, "hc_ffn_down_inject.weight")));
        L.hc_ffn.up = view(ix.get(B(il, "hc_ffn_up.weight")));
        if (!is_qsa(il)) {
            L.qkv_gate = view(ix.get(B(il, "attn_qkv_gate.weight")));
            L.beta_alpha = view(ix.get(B(il, "ssm_beta_alpha.weight")));
            L.ssm_out = view(ix.get(B(il, "ssm_out.weight")));
            L.ssm_conv1d = f32(ix.get(B(il, "ssm_conv1d.weight")));
            L.ssm_a = f32(ix.get(B(il, "ssm_a")));
            L.ssm_dt = f32(ix.get(B(il, "ssm_dt.bias")));
            L.ssm_norm = f32(ix.get(B(il, "ssm_norm.weight")));
        } else {
            L.attn_q = view(ix.get(B(il, "attn_q.weight")));
            L.attn_k = view(ix.get(B(il, "attn_k.weight")));
            L.attn_v = view(ix.get(B(il, "attn_v.weight")));
            L.attn_out = view(ix.get(B(il, "attn_output.weight")));
            L.q_norm = f32(ix.get(B(il, "attn_q_norm.weight")));
            L.k_norm = f32(ix.get(B(il, "attn_k_norm.weight")));
            L.idx_q = view(ix.get(B(il, "indexer.q_proj.weight")));
            L.idx_k = view(ix.get(B(il, "indexer.k_proj.weight")));
            L.idx_q_norm = f32(ix.get(B(il, "indexer.q_norm.weight")));
            L.idx_k_norm = f32(ix.get(B(il, "indexer.k_norm.weight")));
        }
        L.gate_inp = view(ix.get(B(il, "ffn_gate_inp.weight")));
        L.gate_exps = view(ix.get(B(il, "ffn_gate_exps.weight")));
        L.up_exps = view(ix.get(B(il, "ffn_up_exps.weight")));
        L.down_exps = view(ix.get(B(il, "ffn_down_exps.weight")));
        L.gate_sh = view(ix.get(B(il, "ffn_gate_shexp.weight")));
        L.up_sh = view(ix.get(B(il, "ffn_up_shexp.weight")));
        L.down_sh = view(ix.get(B(il, "ffn_down_shexp.weight")));
        L.gate_inp_sh = view(ix.get(B(il, "ffn_gate_inp_shexp.weight")));
        if (L.gate_inp_sh.valid() && L.gate_inp_sh.out == 0) L.gate_inp_sh.out = 1;   // 1-D [2048] -> 1 行
        if (L.gate_inp_sh.valid()) { L.gate_inp_sh.out = 1; L.gate_inp_sh.row_bytes = (size_t) L.gate_inp_sh.in * 4; }
        if (il == 1) {
            L.ple_key = view(ix.get(B(il, "ple_key.weight")));
            L.ple_value = view(ix.get(B(il, "ple_value.weight")));
            L.ple_norm_key = f32(ix.get(B(il, "ple_norm_key.weight")));
            L.ple_norm_query = f32(ix.get(B(il, "ple_norm_query.weight")));
            L.ple_norm_conv = f32(ix.get(B(il, "ple_norm_conv.weight")));
            const ggml_tensor* c = ix.get(B(il, "ple_conv1d.weight"));
            L.ple_conv1d = c ? (const uint16_t*) c->data : nullptr;
        }
    }
    // MTP：只有加载模型时打开 load_mtp 才在
    if (ix.by_name.count("blk.40.nextn.eh_proj.weight")) {
        MtpW& M = w.mtp; LayerW& L = M.L; const int il = 40;
        L.hc_attn.norm = f32(ix.get(B(il, "hc_attn_norm.weight")));
        L.hc_attn.down_inject = view(ix.get(B(il, "hc_attn_down_inject.weight")));
        L.hc_attn.up = view(ix.get(B(il, "hc_attn_up.weight")));
        L.hc_ffn.norm = f32(ix.get(B(il, "hc_ffn_norm.weight")));
        L.hc_ffn.down_inject = view(ix.get(B(il, "hc_ffn_down_inject.weight")));
        L.hc_ffn.up = view(ix.get(B(il, "hc_ffn_up.weight")));
        L.attn_q = view(ix.get(B(il, "attn_q.weight"))); L.attn_k = view(ix.get(B(il, "attn_k.weight")));
        L.attn_v = view(ix.get(B(il, "attn_v.weight"))); L.attn_out = view(ix.get(B(il, "attn_output.weight")));
        L.q_norm = f32(ix.get(B(il, "attn_q_norm.weight"))); L.k_norm = f32(ix.get(B(il, "attn_k_norm.weight")));
        L.idx_q = view(ix.get(B(il, "indexer.q_proj.weight"))); L.idx_k = view(ix.get(B(il, "indexer.k_proj.weight")));
        L.idx_q_norm = f32(ix.get(B(il, "indexer.q_norm.weight"))); L.idx_k_norm = f32(ix.get(B(il, "indexer.k_norm.weight")));
        L.gate_inp = view(ix.get(B(il, "ffn_gate_inp.weight")));
        L.gate_exps = view(ix.get(B(il, "ffn_gate_exps.weight"))); L.up_exps = view(ix.get(B(il, "ffn_up_exps.weight")));
        L.down_exps = view(ix.get(B(il, "ffn_down_exps.weight")));
        L.gate_sh = view(ix.get(B(il, "ffn_gate_shexp.weight"))); L.up_sh = view(ix.get(B(il, "ffn_up_shexp.weight")));
        L.down_sh = view(ix.get(B(il, "ffn_down_shexp.weight")));
        L.gate_inp_sh = view(ix.get(B(il, "ffn_gate_inp_shexp.weight")));
        L.gate_inp_sh.out = 1; L.gate_inp_sh.row_bytes = (size_t) L.gate_inp_sh.in * 4;
        M.eh_proj = view(ix.get(B(il, "nextn.eh_proj.weight")));
        M.enorm = f32(ix.get(B(il, "nextn.enorm.weight"))); M.hnorm = f32(ix.get(B(il, "nextn.hnorm.weight")));
        M.head_norm = f32(ix.get(B(il, "nextn.hc_head_norm.weight")));
        M.head_down = view(ix.get(B(il, "nextn.hc_head_down.weight"))); M.head_up = view(ix.get(B(il, "nextn.hc_head_up.weight")));
        M.loaded = true;
    }
    w.hc_head.norm = f32(ix.get("output_hc_norm.weight"));
    w.hc_head.down = view(ix.get("output_hc_down.weight"));
    w.hc_head.up = view(ix.get("output_hc_up.weight"));
    w.output = view(ix.get("output.weight"));
    w.tok_embd = ix.get("token_embd.weight");
    w.ple_table = ix.get("per_layer_token_embd.weight");
    if (!ix.missing.empty()) {
        for (auto& n : ix.missing) std::fprintf(stderr, "q4d: missing tensor %s\n", n.c_str());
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
