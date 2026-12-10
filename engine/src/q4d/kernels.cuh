#pragma once
// M1 朴素 kernel：语义见 docs/MODEL-SEMANTICS.md。全部 FP32，正确优先。
#include "common.hpp"
#include "gemv.hpp"

namespace q4d {

// ---- HC
void hc_norm(const float* R, const float* w, float* xn, cudaStream_t st);                 // R[4][2048] -> xn[8192]
void hc_lo(const float* v, int n_lo, float* lo, float* inj, cudaStream_t st);
// v[i] = Σ_s scale_s * P[s][i]（i < rows），lo = silu(v[0:256]/4)；v 全部写出（inject 行供 combine 用）
void hc_lo_ss(const float* P, int rows, const float* ss, float* lo, float* v, cudaStream_t st);              // lo=silu(v/4), inj=v[n_lo..]/4
void hc_mix_out(const float* xn, const float* gate, float* mixed, cudaStream_t st);        // mean_s xn*sigmoid(gate)
void hc_combine(float* R, const float* y, const float* inj, cudaStream_t st);              // R[s] += y*2*sigmoid(inj[s])
void hc_init(float* R, const float* x0, cudaStream_t st);
// 多行发射（M3 verify）：n 行，各指针每行前进对应步长（float / Q8_1Block 个数）；默认单行
struct HcRows { int n = 1; size_t P = 0, ss = 0, xw = 0, mixed = 0, v = 0, qm = 0, R = 0, y = 0, ye = 0, shg = 0;
                // MoE 汇总直接读并集输出（省掉 moe_gather）：第 k 槽 = yd[(umap[r*8+k]*vmax + r)*N_EMBD]；共享专家仍在 ye[TOPK]
                const int32_t* umap = nullptr; const float* yd = nullptr; int vmax = 0; };
// ---- HC 融合版：ss = 每路 8 个平方和分片（[4][8]），由产出 R 的 kernel 写，供下一次 HC_MIX 的归一化用
// 以下 *_ss kernel 同时写出 xw = R * w_next（下一次 HC_MIX 的归一化权重），供降维矩阵乘与 mix_out 使用
void hc_init_ss(float* R, const float* x0, float* ss, const float* w_next, float* xw, cudaStream_t st,
                int rows = 1, size_t sr = 0, size_t sx0 = 0, size_t sss = 0);
// y 给定时 R += y*2σ(v[256+s]/4)；y == nullptr 时 y = Σ_k ye[k] + ye[8]*σ(shg)（MoE 汇总）
void hc_combine_ss(float* R, const float* y, const float* ye, const float* shg, const float* v, float* ss,
                   const float* w_next, float* xw, cudaStream_t st, HcRows ro = HcRows());
// xn = xw * scale_s（物化 HC 归一化后的输入，供通用 GEMV 用；MTP 层的 HC 权重是 Q5_K）
void hc_xn(const float* xw, const float* ss, float* xn, cudaStream_t st);
// MTP 输入：X[s] = [rmsnorm(e)*enorm, rmsnorm(h[s])*hnorm[s]]（4 路，每路 4096）
void mtp_input(const float* e, const float* h, const float* enorm, const float* hnorm, float* X, cudaStream_t st, int rows = 1);
// 只重算分片（调试：teacher forcing 注入 R 之后）
void hc_ss(const float* R, float* ss, const float* w_next, float* xw, cudaStream_t st, int rows = 1);
// HC_MIX 后半合一：lo = silu(Σ_s sc_s P_s / 4) -> gate = up·lo（Q8_0 256→8192）-> mixed[d] = mean_s xw*sc_s*σ(gate)
// 每块覆盖每行的 32 个 d；块 0 顺带写出 v[0..rows)；qmixed 非空时块内量化成 q8_1
void hc_up_mix(const WView& up, const float* P, int rows, const float* ss, const float* xw, float* mixed, float* v, cudaStream_t st,
               Q8_1Block* qmixed = nullptr, HcRows ro = HcRows());
// P3c 原型：split + up_mix 融合（T=1，全网格屏障），逐位与 gemv_hc_split + hc_up_mix 相同
void hc_split_upmix(const WView& down, const WView& up, const float* xw, const float* ss, float* P, float* mixed, float* v,
                    cudaStream_t st, Q8_1Block* qm);
// 保留原调度供开关回退和微基准对拍。
void hc_up_mix_legacy(const WView& up, const float* P, int rows, const float* ss, const float* xw, float* mixed, float* v, cudaStream_t st,
                      Q8_1Block* qmixed, HcRows ro);
// mixed = mean_s (R*w*scale_s) * σ(gate)，scale 由 ss 算
void hc_mix_out_ss(const float* xw, const float* ss, const float* gate, float* mixed, cudaStream_t st);
// GDN 前处理合一：gates + conv + silu + q/k 的 l2 norm
void gdn_pre(const float* qkv, float* cs, const float* convw, float* c, const float* ba, const float* dt, const float* a,
             float* beta, float* g, cudaStream_t st, float* cs_out = nullptr);   // cs_out 为空时原地更新
// Packed projection/activation rows. The output ring has five slots for rows <= 4, fourteen otherwise.
void gdn_pre_rows(const float* qkvz, float* cs, const float* convw, float* c, const float* ba, const float* dt,
                  const float* a, float* beta, float* g, const int32_t* current, int rows, cudaStream_t st);

// ---- GDN
// conv: qkv[8192] + 状态 cs[8192][3] -> c[8192]（silu），并更新 cs；随后对 q/k 头做 l2 norm
void gdn_conv(const float* qkv, float* cs, const float* w, float* c, cudaStream_t st);
void gdn_gates(const float* ba, const float* dt, const float* a, float* beta, float* g, cudaStream_t st);
// 递归：S[32][128][128]（转置存放），q/k=c[0:2048]/c[2048:4096]，v=c[4096:8192] -> o[32][128]
void gdn_recur(float* S, const float* c, const float* beta, const float* g, float* o, cudaStream_t st, float* S_out = nullptr);
void gdn_out_norm(const float* o, const float* z, const float* w, float* on, cudaStream_t st, Q8_1Block* q = nullptr,
                  int rows = 1, size_t so = 0, size_t sz = 0, size_t sq = 0);   // rmsnorm*w*sigmoid(z)；多行：各指针行距
void gdn_recur_rows(float* S, const float* c, const float* beta, const float* g, float* o,
                    const int32_t* current, int rows, cudaStream_t st);
bool gdn_fused_enabled();
bool gdn_deep_enabled();
// Intermediate S slots contain tile-local update records. Complete the chosen
// slot with gdn_deep_commit before exposing it to the next decoder operation.
void gdn_fused_deep(float* S, float* cs, const float* qkvz, const float* convw, const float* ba, const float* dt,
                    const float* a, const float* norm, float* c, float* beta, float* decay, float* on,
                    Q8_1Block* qo, const int32_t* current, int rows, cudaStream_t st);
struct GdnStateLayers { float* state[N_LAYER]; };
void gdn_deep_commit(const GdnStateLayers& layers, int count, const int32_t* committed_slot,
                     const int32_t* device_a, int host_a, int rows, cudaStream_t st);
// The single-row specialization also writes the next slot, since two heads read the same q/k history.
void gdn_fused(float* S, float* cs, const float* qkvz, const float* convw, const float* ba, const float* dt,
               const float* a, const float* norm, float* o, float* on, Q8_1Block* q,
               const int32_t* current, int rows, cudaStream_t st);

// ---- QSA（≤ 2051 个可见 cell 时等价于全注意力；M1 只做这一段）
// qg[8192]、k[512]、v[512] -> qn[16][256]（norm+rope）、gate[4096]；k/v norm+rope 后写 f16 到 tail 槽
// pos_n[0] = 位置，pos_n[1] = 写入前的 tail 长度（K/V 写到 tail + pos_n[1]*512）
void qsa_prep(const float* qg, const float* k, const float* v, const float* qnw, const float* knw, const int32_t* pos_n,
              float* qn, float* gate, uint16_t* k_tail, uint16_t* v_tail, cudaStream_t st, float* k_f32 = nullptr, int rows = 1);
// 注意力：cell [0, n_base) 来自 base K/V（f16 [n][512]），[n_base, n_base+n_tail) 来自 tail
// 注意 cells[0..*n_cells) 这些 cell（< n_base 的在 base K/V，其余在 tail）
void qsa_attn(const float* qn, const uint16_t* kb, const uint16_t* vb, int n_base, const uint16_t* kt,
              const uint16_t* vt, const int32_t* cells, const int32_t* n_cells, const float* gate, float* o,
              cudaStream_t st, float* o_pregate = nullptr, Q8_1Block* q = nullptr, int rows = 1);
void advance_pos(int32_t* pos_n, cudaStream_t st, bool commit_state = false, int rows = 1);
// Small host-KV caches can overflow. The planner selects one pair of base
// pointers for the entire union before any attention CTA runs.
void qsa_attn_indirect(const float* qn, const uint16_t* const* kb, const uint16_t* const* vb,
                       int n_base, const uint16_t* kt, const uint16_t* vt, const int32_t* cells,
                       const int32_t* counts, const float* gate, float* o, cudaStream_t st,
                       float* opre, Q8_1Block* qo, int rows);

// ---- MoE
void router_top8(const float* logits, int32_t* ids, float* w, cudaStream_t st, int rows = 1);   // 多行：logits 行距 N_EXPERT，ids/w 行距 8            // softmax + top8 + 归一化
// M3 MoE 并集（见 kernels.cu）
void moe_union(const int32_t* ids, const float* rw, int T, int vmax, int umax, int32_t* uids, int32_t* umap, float* uw, cudaStream_t st);
// 路由 + 并集合一（T ≤ 4）：等价于 router_top8(T 行) + moe_union，结果逐位相同
void router_union(const float* logits, int32_t* ids, float* w, int T, int vmax, int umax, int32_t* uids, int32_t* umap, float* uw,
                  cudaStream_t st);
// 门控 GEMV（F32 256×2048）+ 路由 + 并集合一（T ≤ 16；T=1 时不求并集）；与 gemv + router_top8 / router_union 逐位相同
double deep_union_avg_reset();   // 深路由（T > 4）平均并集专家数，读后清零
void gate_router(const WView& w, const float* x, size_t xs, float* logits, int32_t* ids, float* rw, int T, int vmax, int umax,
                 int32_t* uids, int32_t* umap, float* uw, cudaStream_t st, DeepExpertTasks* tasks = nullptr);
void moe_gather(const float* yd, const int32_t* umap, int T, int vmax, float* ye, size_t ye_stride, cudaStream_t st);
void swiglu(const float* g, const float* u, float* h, int n, cudaStream_t st, Q8_1Block* q = nullptr);   // silu(g)*u
// P4: MoE 并集稀疏 SwiGLU，只算 umap 命中的 (slot, r) 与共享专家槽 (umax, r)
void swiglu_umap(const float* g, const float* u, float* h, const int32_t* umap, int T, int vmax, int umax, cudaStream_t st,
                 Q8_1Block* q = nullptr);
void moe_combine(const float* ye, const float* ysh, const float* sh_gate, float* y, cudaStream_t st);

// ---- PLE（第 1 层）
// 深验证（T ≥ 5，深环）：T 行 PLE 两次发射（逐位同 ple_apply 逐行调用）
void ple_apply_rows(float* R, const float* key, const float* value, const float* nk, const float* nq, const float* nc,
                    const uint16_t* convw, float* hist, cudaStream_t st, float* ss, const float* wn, float* xw,
                    const int32_t* current, int rows, size_t rs, size_t ks, size_t vs, size_t sss, size_t xs);
void ple_apply(float* R, const float* key, const float* value, const float* nk, const float* nq, const float* nc,
               const uint16_t* convw, float* hist, cudaStream_t st, float* ss = nullptr, const float* w_next = nullptr,
               float* xw = nullptr, const int32_t* current = nullptr, int row = 0, bool deep = false);

// ---- 杂项
void argmax(const float* x, int n, int32_t* out, float* tmp_val, int32_t* tmp_idx, cudaStream_t st);
// MTP 草稿：argmax（同 argmax 的比较规则）+ 可选子词表映射 subids + 写 tok（及可选 tok2）+ 可选 top-1 概率；ts 需 256 个
void argmax_prob(const float* x, int n, float* tv, int32_t* ti, float* ts, const int32_t* subids, int32_t* tok, int32_t* tok2,
                 float* prob, cudaStream_t st);
// 多行：x 行距 xs，out[r]；tmp 需 rows*256 个
void argmax_rows(const float* x, int n, size_t xs, int rows, int32_t* out, float* tmp_val, int32_t* tmp_idx, cudaStream_t st);
// dst[i] = src 的第 ids[i] 行（字节拷贝；用于打包草稿子词表的 LM head 行）
void gather_rows(const uint8_t* src, size_t row_bytes, const int32_t* d_ids, int n, uint8_t* dst, cudaStream_t st);
// *v = table[*v]（子词表下标 -> 词表 id）
void remap_index(int32_t* v, const int32_t* table, cudaStream_t st);
// llama.cpp mmvq 的激活量化仿真：x -> 每 32 个一块 q8_1 量化再反量化
void q8_qdq(const float* x, float* y, int n, cudaStream_t st);
void scale_add(float* y, const float* x, float s, int n, cudaStream_t st);

}  // namespace q4d
