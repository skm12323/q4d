#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define Q4D_CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); std::abort(); } } while (0)

namespace q4d {

// 与 ggml_type 数值一致（只列用到的）
enum class WType : int32_t { F32 = 0, F16 = 1, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ4_NL = 20, BF16 = 30 };

// 一个二维（或按专家三维）权重的设备视图：y[r] = Σ_c W[r][c] * x[c]
struct WView {
    const uint8_t* p = nullptr;   // 设备指针（GGUF 原始字节）
    WType type = WType::F32;
    int32_t in = 0;               // ne0：输入维（每行元素数）
    int32_t out = 0;              // ne1：输出行数
    int32_t n_mat = 1;            // ne2：专家数（非专家为 1）
    size_t row_bytes = 0;         // nb1
    size_t mat_bytes = 0;         // nb2
    bool valid() const { return p != nullptr; }
};

constexpr int N_EMBD = 2048, N_LAYER = 40, HC = 4, HC_LR = 256, N_VOCAB = 248320;
constexpr int N_HEAD = 16, N_HEAD_KV = 2, HEAD_DIM = 256, ROPE_DIMS = 64;
constexpr int GDN_HK = 16, GDN_HV = 32, GDN_S = 128, GDN_CONV = 4, GDN_QKV = 8192, GDN_INNER = 4096;
constexpr size_t GDN_STATE_SIZE = GDN_HV * GDN_S * GDN_S, GDN_CONV_HISTORY_SIZE = GDN_QKV * (GDN_CONV - 1);
constexpr size_t PLE_HISTORY_SIZE = HC * N_EMBD * 9;
// Shallow verifies always write into the original five-slot ring. A deep
// verify may start in either ring and uses the full allocation.
constexpr int MTP_MAX_DRAFT = 3;
constexpr int RECUR_SLOTS = MTP_MAX_DRAFT + 2;
constexpr int VMAX_DEEP = 13, DEEP_SLOTS = VMAX_DEEP + 1;
constexpr int N_EXPERT = 256, TOPK = 8, FF_EXP = 512;
constexpr int IDX_HEADS = 4, IDX_DIM = 128, IDX_TOPK = 2048, KPOOL = 4;
constexpr int IDX_CELL_STRIDE = IDX_TOPK + 8, IDX_COUNT_STRIDE = 8;
constexpr float RMS_EPS = 1e-6f, ROPE_BASE = 1e7f;
inline bool is_qsa(int il) { return il % 4 == 3; }

// P4: 回退到旧的深验证分批路径（稠密 ≤ 8、QSA ≤ 6、专家 ≤ 4、未共享 HC split/up_mix）
inline bool deep_chunk_old() {
    static const bool old = [] {
        const char* e = std::getenv("Q4D_DEEP_CHUNK_OLD");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return old;
}

// P4: 深验证 int8 mma 与统一整块精确整数点积算术（默认开；Q4D_MMA=0 完整回退到原 dp4a 算术与实现）
inline bool mma_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("Q4D_MMA");
        return !e || e[0] == '\0' || e[0] != '0';
    }();
    return on;
}

// 深验证路由专家走 mma 的命中行数阈值（默认 3，可由 Q4D_MMA_NH=1..5 调优）
inline int mma_expert_nh() {
    static const int nh = [] {
        const char* e = std::getenv("Q4D_MMA_NH");
        if (!e || e[0] == '\0') return 3;
        const int v = std::atoi(e);
        return v < 1 ? 1 : (v > 5 ? 5 : v);
    }();
    return nh;
}

}  // namespace q4d
