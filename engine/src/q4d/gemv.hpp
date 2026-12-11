#pragma once
// GEMV 的主机侧接口（可被 .cpp 包含）
#include "common.hpp"

namespace q4d {

// 权重从第 r0 行开始，输出从 y[0] 开始。mode 0 写入，1 累加。
// mat: 专家下标；mat_ids != nullptr 时从设备数组 mat_ids[mat_slot] 读
struct GemvArgs {
    WView w; const float* x; float* y; int r0 = 0; int nrows = -1; int mode = 0;
    const int32_t* mat_ids = nullptr; int mat_slot = 0; int mat = 0;
    const float* y_scale = nullptr; int y_scale_idx = 0;   // 输出乘以 y_scale[idx]（专家路由权重）
    // xmode = XM_HCNORM：x 是 R*w（8192 = 4 路 x 2048），每路再乘 RMS 缩放 scale_s（由 x3 里每路 8 个平方和分片算出）。
    // 缩放因子在点积外按路相乘，不物化输入。仅支持 Q8_0 权重。
    int xmode = 0; const float* x2 = nullptr; const float* x3 = nullptr;
};
enum { XM_PLAIN = 0, XM_HCNORM = 3 };

void gemv(const GemvArgs& a, cudaStream_t st);
// 多行（M3 verify）：rows 个独立 GEMV，x/y 每行前进 x_stride/y_stride；与单行逐位相同
void gemv_rows(const GemvArgs& a, int rows, size_t x_stride, size_t y_stride, cudaStream_t st);

// 批量 GEMV：一次发射处理若干个互相独立的 GemvArgs（每个 job 占 gridDim.y 的一格）。
// jobs 数组需在设备内存里（指针在 CUDA graph 捕获后不能变，所以由调用方预先建好并保持存活）。
void gemv_batch(const GemvArgs* d_jobs, int n_jobs, int max_blocks, cudaStream_t st, int smem_floats = 0);
// 每行分给几个 warp（按输入长度）；一个块 8 个 warp，处理 8/wpr 行
#ifdef __CUDACC__
#define Q4D_HD __host__ __device__
#else
#define Q4D_HD
#endif
Q4D_HD inline int gemv_wpr(int in) { return in >= 8192 ? 8 : in >= 4096 ? 4 : in >= 2048 ? 2 : 1; }
inline int gemv_blocks(const GemvArgs& a) {
    const int rows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    const int rpb = 8 / gemv_wpr(a.w.in);
    return (rows + rpb - 1) / rpb;
}
// HC 降维（Q8_0，in = 4×2048，x = R*w）：按路拆 K，P[s*out + r] 为第 s 路的部分和，缩放与求和由 hc_lo_ss 完成
void gemv_hc_split(const GemvArgs& a, float* P, cudaStream_t st, int rows = 1, size_t x_stride = 0, size_t p_stride = 0);
// 原版标量权重访存，供微基准对照。
void gemv_hc_split_legacy(const GemvArgs& a, float* P, cudaStream_t st, int rows, size_t x_stride, size_t p_stride);
// 调试开关：对量化权重的 GEMV，先把激活按 q8_1 量化再反量化（仿真 llama.cpp mmvq），便于逐层严格对齐
void gemv_set_emulate_q8(bool on);
bool gemv_emulate_q8();

// 每块 32 个有符号字节，按 DP4A 的顺序打包。d 和 s 保留 FP32。
struct alignas(8) Q8_1Block {
    int32_t qs[8];
    float d, s;
};
static_assert(sizeof(Q8_1Block) == 40);

// in 是 32 的倍数，1 <= tokens <= VMAX_DEEP。qx 布局为 [tokens][in / 32]。
void gemv2_quantize(const float* x, Q8_1Block* qx, int in, int tokens, cudaStream_t st);

struct Gemv2Args {
    GemvArgs a;
    const Q8_1Block* qx = nullptr;  // 量化权重用 qx，浮点权重用 a.x[t][in]
    // 各列共享权重、mat_ids 和行范围。a.y[t * y_stride + r]，0 默认紧排 nrows。
    size_t y_stride = 0;
    // 以 float 为单位，0 表示各列共享。HC 的 x3 每列是 HC * 8 个平方和分片。
    size_t x3_stride = 0, y_scale_stride = 0;
    int block0 = 0;  // 批量时，本 job 前所有 job 的 gemv2_blocks 之和
    int skip_neg = 0;  // 1: mat_ids[mat_slot] < 0 时整个 job 跳过（M3 MoE 并集表）
    // 融合 swiglu（专家 down）：输入 = silu(sg)*su（列 t 在 +t*in），在 kernel 内量化，不读 qx
    const float* sg = nullptr; const float* su = nullptr;
    // P3b：并集专家只算命中的行。umap[r*8+k] = 第 r 行第 k 个专家的并集槽；非空时 v3 路由 job 只处理 umap 里命中 mat_slot 的行
    const int32_t* umap = nullptr;
};

// K-quant 的 in 是 256 的倍数。XM_HCNORM 用于 Q8_0，in = HC * N_EMBD。
int gemv2_blocks(const Gemv2Args& j);
void gemv2(const Gemv2Args& j, int tokens, cudaStream_t st);
// d_jobs 按 block0 排列，total_blocks 为所有 job 的块数之和。单次发射，支持混合权重格式。
// job 表、输入与输出均由调用方持有，可在同一 stream 上量化后直接发射或捕获进 graph。
void gemv2_batch(const Gemv2Args* d_jobs, int n_jobs, int total_blocks, int tokens, cudaStream_t st);
// Plain verify projections, one launch per batch. Reads host descriptors only.
// Returns false without launching for unsupported batches or Q4D_DENSE_DEEP=0.
bool gemv2_dense_deep(const Gemv2Args* h_jobs, int n_jobs, int tokens, cudaStream_t st);

// Device-only work list produced alongside the deep router's union table.
struct DeepExpertGroup {
    uint16_t rows;  // source token indices in ascending order, four bits each
    uint8_t hits, slot;
};
static_assert(VMAX_DEEP <= 16 && VMAX_DEEP * TOPK <= 256 && sizeof(DeepExpertGroup) == 4);
struct DeepExpertTasks {
    int count;
    union {
        DeepExpertGroup groups[VMAX_DEEP * TOPK];  // legacy, count is the number of four-hit groups
        uint16_t masks[VMAX_DEEP * TOPK];          // deep2, indexed by union slot, count is the union size
    };
};
bool expert_deep2_enabled();

// 默认在捕图前建 plan（Q4D_EXPERT_GEMV=0 关闭）。表中先放 K-quant，再放共享 Q8，最后可放单行 F32。
struct ExpertGemvPlan {
    int stripes = 0, routed = 0, shared = 0, scalar = 0;
    bool down = false;
    int kt = 0;                        // 路由专家格式：4/5/6 = Q4_K/Q5_K/Q6_K
    bool fuse_swiglu = false;          // down：全部 job 都给了 sg/su
    bool v3 = false;                   // T=2..4，建计划时由 Q4D_EXPERT_V3 选择
    bool pf_shared = false;            // P3b：共享专家权重在 pdl_sync 前预取进 L2（Q4D_EXPERT_PF=0 关）
    int pipe_sms = 0;                  // T=1..4 四级流水的 SM 数，Q4D_EXPERT_PIPE=0 时为 0
    // 融合路由（gate/up，T=1）：每个路由 CTA 从 rl[256] 自算 top-8（与 k_router 相同），块 0 写回 ids/rw
    const float* rl = nullptr; int32_t* ids_out = nullptr; float* rw_out = nullptr;
};
void expert_plan_set_router(ExpertGemvPlan& p, const float* rl, int32_t* ids, float* rw);
// MoE 融合（路由进 gate/up、swiglu 进 down）。实测（Claude 与 Codex 两版）在 PDL 下无收益，默认关；Q4D_FUSE=1 打开
bool moe_fuse_enabled();
ExpertGemvPlan make_expert_gemv_plan(const Gemv2Args* jobs, int n_jobs);
// 空 plan 或 T 超出 1..VMAX_DEEP 自动走 gemv2_batch；plan 必须与 d_jobs 对应。
void gemv2_expert_batch(ExpertGemvPlan plan, const Gemv2Args* d_jobs, int n_jobs,
                        int total_blocks, int tokens, cudaStream_t st, const DeepExpertTasks* tasks = nullptr);

// 深验证 LM head（Q6_K、in = 2048、T = 5..13）专用 kernel；不适用时返回 false，由调用方走 gemv2
bool gemv2_head_q6k(const Gemv2Args& j, int T, cudaStream_t st);
}  // namespace q4d
