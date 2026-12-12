#pragma once
// M3 GPU 常驻投机循环用的小 kernel：设备端嵌入（token / PLE）、接受判定、按设备端 a 选择快照提交。
#include "common.hpp"

namespace q4d {

// IQ4_NL 行（GGUF 原样字节，每 32 元素 18B）-> float，与 ggml dequantize_row_iq4_nl 逐位一致
// out[i][0..n_embd) = row(tokens[i])
void embed_iq4nl_rows(const uint8_t* table, size_t row_bytes, const int32_t* tokens, int n, int n_embd, float* out,
                      cudaStream_t st, const int32_t* last_token = nullptr);

struct PleParams {
    const uint8_t* table = nullptr;   // 设备可访问指针（映射的主机内存）
    size_t row_bytes = 0;             // 每行 128 元素 IQ4_NL = 72B
    uint64_t mult[3] = {0, 0, 0};
    uint32_t vocab[16] = {}, offset[16] = {};
    int32_t eos = 0;
    float scale = 1.f;
};
// 第 r 行（r < T）的 PLE 嵌入：位置 pos+r 的 token = vtok[r]，之前的 token 从 vtok / hist 取（pos = pos_n[0]）。
// 与 Decoder::host_embed 的 PLE 部分逐位一致。out 行距 N_EMBD。
void ple_rows(const PleParams& p, const int32_t* hist, const int32_t* pos_n, const int32_t* vtok, int T, float* out,
              cudaStream_t st);

struct AcceptArgs {
    int D = 0;
    const int32_t* deff = nullptr;  // adaptive verify depth (including lookup)
    const int32_t* draft = nullptr;   // [D]
    const int32_t* vtok = nullptr;    // [D+1]：x 与草稿（verify 输入）
    const int32_t* vout = nullptr;    // [D+1]：verify 每行 argmax
    int32_t* pos_n = nullptr;         // 主模型 {pos, n_tail, recurrent slot}，提交前进 a+1
    int32_t* hist = nullptr;          // 历史 token，按绝对位置
    int32_t* x = nullptr;             // 下一轮输入 token（= vout[a]）
    int32_t* a_out = nullptr;
    int32_t* out = nullptr; int32_t* nout = nullptr; int32_t* stop = nullptr; int max_out = 0;
    const int32_t* eog = nullptr; int n_eog = 0;
    int32_t* stats = nullptr;         // [0] 轮数 [1] 接受总数
};
void spec_accept(const AcceptArgs& a, cudaStream_t st);

// dst = base + (*a) * stride（float）拷 n 个 float
void select_rows(float* dst, const float* base, size_t stride, int n, const int32_t* a, cudaStream_t st);
// mtp_pos = {pos_src[0] + off, pos_src[0] + off}
void set_pos_from(int32_t* mtp_pos, const int32_t* pos_src, int off, cudaStream_t st);
// dst[0] = x, dst[1..D] = draft[0..D)
void build_vtok(int32_t* dst, const int32_t* x, const int32_t* draft, int D, cudaStream_t st);
void copy_i32(int32_t* dst, const int32_t* src, cudaStream_t st);
// 条件节点控制（CUDA graph IF/WHILE）：h[i] = (*a >= i+1)，i < n
// M4 P2b 自适应深度
void adapt_reset(int32_t* draft, float* probs, int D, int32_t* deff, bool keep_first, cudaStream_t st);
void set_draft_cond(cudaGraphConditionalHandle h, const float* probs, float td, int k, int32_t* deff, cudaStream_t st,
                    const int32_t* lk_use = nullptr);
void set_verify_conds(const cudaGraphConditionalHandle* h, int n, int32_t* deff, const float* probs, float tv, int32_t* draft,
                      cudaStream_t st, const int32_t* lk_use = nullptr);
void set_catchup_conds(const cudaGraphConditionalHandle* h, int n, const int32_t* a, cudaStream_t st);
// Inside the deep branch, select exact depths (or each accepted catch-up position).
void set_deep_conds(const cudaGraphConditionalHandle* h, int n, const int32_t* value, bool cumulative, cudaStream_t st);
// WHILE 继续条件：!stop && ++ncyc < cap && pos_n[1] + step <= tail_cap && pos_n[0] + step <= ctx_cap
void set_loop_cond(cudaGraphConditionalHandle h, const int32_t* stop, int32_t* ncyc, int cap, const int32_t* pos_n, int step,
                   int tail_cap, int ctx_cap, cudaStream_t st);
// Select the IF for a + 1 rows when the WHILE continues. Set MTP's position to pos_n[0] - a even on exit.
void set_merge_conds(const cudaGraphConditionalHandle* h, int n, const int32_t* a, int32_t* mtp_pos,
                     cudaGraphConditionalHandle loop, const int32_t* stop, int32_t* ncyc, int cap, const int32_t* pos_n,
                     int step, int tail_cap, int ctx_cap, cudaStream_t st);

// ---- P4 查找草稿（后缀匹配，GPU 常驻）。每轮开头：上下文 = hist[0..P) + x（x 在位置 P）。
// lookup_scan：多块扫描历史，求与上下文末尾最长的后缀匹配（≤ kmax），用原子最大值记下 (匹配长度 << 24 | 位置)，同长取最近。
// lookup_decide：先用已知的真实 token 影子评估上一轮的查找提议、更新接受率 EMA；再按本轮匹配出提议，
//   匹配长度 ≥ min_match 且 EMA ≥ thr 时启用：草稿 = 提议（≤ cap ≤ D），概率记 1，有效深度 = 提议长度，use = 1。
//   上一次被采用时 cap = clamp(接受数 + 2, 2, D)。
struct LookupState {
    int32_t prop[VMAX_DEEP - 1]; int32_t lp = 0, pp = 0, cap = 0, use = 0; float ema = 0.5f; uint32_t best = 0;
};
void lookup_scan(const int32_t* hist, const int32_t* pos_n, const int32_t* x, LookupState* lk, int kmax, cudaStream_t st);
void lookup_decide(const int32_t* hist, const int32_t* pos_n, const int32_t* x, LookupState* lk, int32_t* draft, float* probs,
                   int32_t* deff, int dl, int tail_cap, int ctx_cap, int min_match, float thr, float alpha, cudaStream_t st);

// ---- 测量（Q4D_SPEC_LOG）：GPU globaltimer 时间戳、MTP 草稿 top-1 概率、每轮日志
void stamp(uint64_t* buf, const int32_t* cyc, int slot, int nslots, int cap, cudaStream_t st, bool prev_cycle = false);
// out = softmax(logits[0..n))[argmax] = 1 / Σ exp(x - max)
void top1_prob(const float* logits, int n, float* out, cudaStream_t st);
// Ring record: accepted count, D draft probabilities, actual verify row count.
void log_cycle(int32_t* cyc, const int32_t* a, const float* probs, int D, const int32_t* deff, float* logbuf, int cap, cudaStream_t st);

// ---- #2 树形验证 阶段 0（Q4D_TREE_SIM）：只统计、不改输出。
// top3_ids：logits[0..n) 的前 3 名（值大优先、并列取小下标，与 argmax 同一全序），经可选子词表 subids 映射后写 out[0..3)。
// out[0] 必然等于 argmax 草稿；记录核用它自检。
void top3_ids(const float* logits, int n, const int32_t* subids, int32_t* out, cudaStream_t st);
// 每轮一条记录（行宽 4 + D 个 float）：a、有效深度、本轮是否查找草稿、首个被拒位置真 token 在该位置 MTP 候选里的名次
// （0 = 无拒绝；2 / 3 = 第 2 / 3 名命中；4 = 不在前 3；5 = 查找草稿轮被拒；-1 = 自检失败），然后 D 个草稿 top-1 概率。
struct TreeSimArgs {
    int D = 0;
    const int32_t* a = nullptr; const int32_t* deff = nullptr;
    const int32_t* draft = nullptr; const int32_t* vout = nullptr;
    const int32_t* top3 = nullptr;    // [D][3]：每个草稿步 MTP 的前 3 名
    const int32_t* lk_use = nullptr;  // 可空
    const float* probs = nullptr;     // 可空
    float* buf = nullptr; int32_t* cyc = nullptr; int cap = 0;
};
void tree_sim_record(const TreeSimArgs& a, cudaStream_t st);

}  // namespace q4d
