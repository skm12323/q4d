你是一位资深 CUDA 性能工程师，熟悉 sm_90/sm_120 的 cp.async.bulk（TMA）+ mbarrier 流水线、持久化 kernel、CUDA graph 与 PDL（programmatic dependent launch）。

下面是一份完整的任务说明，以及你需要修改的全部源码（附在最后）。你看不到我们的仓库，也没有 GPU；我会把你的代码合进仓库，在 RTX 5090 上编译、逐位对拍和计时。请直接给出实现，不要反问。

**输出要求**
1. 先用中文简述设计（为什么能提速、预期每个阶段 T=1..4 的 µs/层、风险）。
2. 然后给出**完整的修改后代码**：每个改动的函数 / 结构体整段给出（不要只给片段或省略号），并标明它替换附录里的哪一段（按函数名）。新增的函数也整段给出。
3. 不要改动附录之外的接口；`Gemv2Args`、`ExpertGemvPlan` 如需加字段请给出新定义。
4. 用环境变量 `Q4D_EXPERT_PIPE=0` 回退到原实现（原 `expert_stripe` / `k_expert_gemv` 路径保留不删）。

---

## 背景文件（你看不到，内容已在附录里给出相关部分）
- `engine/src/q4d/gemv.cu`：`k_expert_gemv`、`expert_stripe`、`dp_expert_v3`、`expert_pack_up`、`expert_cache_down`、`expert_copy`（cp.async.bulk + mbarrier）、`make_expert_gemv_plan`、`launch_expert`。
- `engine/src/q4d/gemv.hpp`：`Gemv2Args`（含新加的 `umap`：验证时只算命中行）、`ExpertGemvPlan`。
- `engine/src/q4d/decode.cpp`（T=1 的 MoE 表 `b2_gu_` / `b2_down_`）、`decode_verify.cpp`（验证并集表 `bvt_gu_[T]` / `bvt_down_[T]`）。
- `engine/tools/expert_bench.cpp`：微基准（40 层，每层 8T 个专家 + 共享专家，比较"old"与当前路径的输出逐位是否相同）。
- `docs/attempts/expert-gemv-ncu.md`、`docs/attempts/expertv3-sol.md`、`docs/M4-PROGRESS.md` 的"降多行验证成本"和 P3b 两节。

## 现状
- 一个 block（256 线程、8 warp）负责一个专家 job 的一个条带；条带内按 TILE 行（gate/up 8 行、down 16 行）一块，用 `cp.async.bulk` 搬进共享内存，**只有两级缓冲**。每个 warp 算一行，lane 的分工和累加顺序固定。
- 条带数由 `make_expert_gemv_plan` 按 SM 数估算；T=1 每层约 9 个 job（8 路由 + 共享），验证并集表更多。
- 微基准（µs/层，T=1..4；并集按最坏情况 8T 个不同专家）：
  - gate/up Q4_K：11.9 / 19.2 / 25.9 / 36.5；Q5_K：12.3 / 22.2 / 29.9 / 39.8；
  - down Q5_K：7.25 / 14.2 / 22.6 / 32.2；Q6_K：7.73 / 15.1 / 22.3 / 30.6。
- **带宽**：T=1 gate/up Q4_K 每层读约 11.6 MB（8 个路由专家 9.4 MB + 共享 2.2 MB），11.9 µs，约 0.97 TB/s；down Q5_K 约 6.9 MB / 7.25 µs，约 0.95 TB/s。本卡流式读取实测上限约 1.6 TB/s（LM head 达到 1.63）。
- 之前的 ncu：T=1 时只读不算的版本每层也要 15.1 µs（gate/up+down 合计，对比按带宽约 11.5 µs）；T=3 时 MIO Throttle 为主、DRAM 36%。结论是瓶颈在搬运结构（在途字节数、块数、流水深度、尾部），不在点积指令。

## 目标
把专家 kernel 在 T=1..4 的带宽效率从约 60% 提到 ≥ 80%（约 1.3 TB/s 以上）。参考：T=1 gate/up Q4_K ≤ 9 µs/层，down Q5_K ≤ 5.5 µs/层；T=4 相应按字节比例下降。每 µs/层乘以 40 层就是每步的节省。

可以尝试（不限于）：
- 更深的流水线（3–4 级缓冲）、更大的 TILE、每块多份在途搬运；
- 条带 / 块数 / 每 SM 驻留块数的重新划分，减少尾部（最后一波块不满）；
- 一个块跨多个专家或多个条带地连续搬运（持久化的块按任务表领取工作），使搬运永不停顿；
- 合并 gate 与 up 的搬运（同一专家的两份矩阵）；
- 减少每个 tile 的同步（`__syncthreads`、`fence.proxy.async`）。

## 约束（必须）
1. **逐位相同**：每个输出行的算术必须与当前版本完全一致——同一个 warp 内 lane 的分工、`dp_expert_v3` / `dp_q8_0` 里按块的累加顺序、`warp_sum`、`y_scale` 的乘法都不变。这样 T=1 与验证第 r 行逐位一致，`expert_bench` 的 bitwise 列全部 PASS，解码输出与当前版本逐字相同。只允许改数据搬运、任务划分、共享内存布局和调度。
2. 保留 `umap` 命中行的逻辑（验证时只算命中行）和 `skip_neg`（空槽跳过）。
3. 可被 CUDA graph 捕获，PDL 照现有写法（`pdl_sync` 之前只能做不依赖上游的事；注意：等待中的块会占着 SM，之前 up_mix 的实验里提前占资源反而拖慢了前一个 kernel）。
4. 用环境变量 `Q4D_EXPERT_PIPE=0` 回退到当前实现，方便我 A/B。

## 验证（我来跑）
- `engine/build/expert_bench`：各阶段 T=1..4 的 µs/层与 bitwise。
- `bench/m4_suite.sh engine/build/q4d_spec A`：GPU == GREEDY，验证 / 草稿时间。
- `bench/adapt24.sh`：24 条提示速度。
- 必要时 nsys：`bench/nsys_verify.sh`。

---

## 附录 A：engine/src/q4d/gemv.hpp（相关结构体）
```cpp
struct GemvArgs {
    WView w; const float* x; float* y; int r0 = 0; int nrows = -1; int mode = 0;
    const int32_t* mat_ids = nullptr; int mat_slot = 0; int mat = 0;
    const float* y_scale = nullptr; int y_scale_idx = 0;   // 输出乘以 y_scale[idx]（专家路由权重）
    // xmode = XM_HCNORM：x 是 R*w（8192 = 4 路 x 2048），每路再乘 RMS 缩放 scale_s（由 x3 里每路 8 个平方和分片算出）。
    // 缩放因子在点积外按路相乘，不物化输入。仅支持 Q8_0 权重。
    int xmode = 0; const float* x2 = nullptr; const float* x3 = nullptr;
};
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
struct ExpertGemvPlan {
    int stripes = 0, routed = 0, shared = 0, scalar = 0;
    bool down = false;
    int kt = 0;                        // 路由专家格式：4/5/6 = Q4_K/Q5_K/Q6_K
    bool fuse_swiglu = false;          // down：全部 job 都给了 sg/su
    bool v3 = false;                   // T=2..4，建计划时由 Q4D_EXPERT_V3 选择
    bool pf_shared = false;            // P3b：共享专家权重在 pdl_sync 前预取进 L2（Q4D_EXPERT_PF=0 关）
    // 融合路由（gate/up，T=1）：每个路由 CTA 从 rl[256] 自算 top-8（与 k_router 相同），块 0 写回 ids/rw
    const float* rl = nullptr; int32_t* ids_out = nullptr; float* rw_out = nullptr;
};
```

## 附录 B：common.hpp 中用到的常量
```cpp
constexpr int N_EMBD = 2048, N_LAYER = 40, HC = 4, HC_LR = 256, N_VOCAB = 248320;
constexpr int N_EXPERT = 256, TOPK = 8, FF_EXP = 512;
constexpr int IDX_HEADS = 4, IDX_DIM = 128, IDX_TOPK = 2048, KPOOL = 4;
constexpr int IDX_CELL_STRIDE = IDX_TOPK + 8, IDX_COUNT_STRIDE = 8;
__device__ __forceinline__ void pdl_sync() { pdl_wait(); pdl_launch(); }

inline bool pdl_enabled() {
    static const bool on = std::getenv("Q4D_NO_PDL") == nullptr;
    return on;
```

## 附录 C：engine/src/q4d/gemv.cu 第 340–1270 行（专家 GEMV 的点积、搬运、流水线、计划与启动）
```cpp

// 每个 warp 处理几行（只对 wpr == 1 的 Q4_K/Q5_K：专家 gate/up in=2048、down in=512）。
// 多行时每个超块迭代同时发出 R 行的读，提高在途字节；每行内累加顺序与单行完全相同 -> 结果逐位不变。
__host__ __device__ int gemv2_rpw(WType type, int in) {
#ifndef Q4D_RPW
#define Q4D_RPW 4   // 专家形状每 warp 逐行循环 4 行（in=2048 时 2 行），摊薄序言；结果与单行逐位相同
#endif
    if (Q4D_RPW > 1 && (type == WType::Q4_K || type == WType::Q5_K) && gemv2_wpr(type, in) == 1) return in <= 512 ? Q4D_RPW : (Q4D_RPW > 2 ? 2 : Q4D_RPW);
    return 1;
}

// Q8_0 和 Q6_K 的 GGUF 块仅保证 2B 对齐。两次 16 位读，不跨块。
__device__ __forceinline__ uint32_t load_word_u16(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) h[0] | ((uint32_t) h[1] << 16);
}

template <int T, bool HCNORM>
__device__ __forceinline__ void dp_q8_0(const uint8_t* row, const Q8_1Block* x, int nx,
                                       int lane, int part, int wpr, const float* hc, float (&sum)[T]) {
    // 每 8 lane 读一个 34B 块，每 lane 做连续 4 个元素。
    for (int b = 4 * part + lane / 8; b < nx; b += 4 * wpr) {
        const uint8_t* blk = row + b * 34;
        const float d = h2f(*(const uint16_t*) blk);
        const int w = (int) load_word_u16(blk + 2 + 4 * (lane & 7));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const Q8_1Block& a = x[t * nx + b];
            float dw = d;
            if constexpr (HCNORM) dw *= hc[t * HC + b / (N_EMBD / 32)];
            sum[t] = __fmaf_rn(dw * a.d, (float) __dp4a(w, a.qs[lane & 7], 0), sum[t]);
        }
    }
}

// 相邻两个子块的 scale/min 各占一个字节，按对解包；共享内存只需读 2 或 3 个半字。
__device__ __forceinline__ void expert_scale_pair(int group, const uint8_t* sc, int& s0, int& m0, int& s1, int& m1) {
    const uint16_t* pair = reinterpret_cast<const uint16_t*>(sc + (group & 2));
    unsigned s = pair[0], m = pair[2];
    if (group < 4) {
        s &= 0x3f3f; m &= 0x3f3f;
    } else {
        const unsigned hi = pair[4];
        s = ((s >> 2) & 0x3030) | (hi & 0x0f0f);
        m = ((m >> 2) & 0x3030) | ((hi >> 4) & 0x0f0f);
    }
    s0 = s & 255; s1 = s >> 8;
    m0 = m & 255; m1 = m >> 8;
}

template <int T, bool Q5, bool PAIRED = false>
__device__ __forceinline__ void dp_q45_K(const uint8_t* row, const Q8_1Block* x, int nx,
                                        int lane, int part, int wpr, float (&sum)[T]) {
    // lane 的 4 个量化字节分别覆盖同一 64 元素组的低/高半部。
    const int group = 2 * (lane / 8), word = lane & 7;
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI1 = 0x10101010u;
    for (int b = part; b < nx / 8; b += wpr) {
        const uint8_t* blk = row + b * (Q5 ? 176 : 144);
        const float d = h2f(*(const uint16_t*) blk);
        // 每个子块的 min 修正均分给负责它的 8 个 lane。
        const float dm = h2f(*(const uint16_t*) (blk + 2)) * 0.125f;
        int s0, m0, s1, m1;
        if constexpr (PAIRED) expert_scale_pair(group, blk + 4, s0, m0, s1, m1);
        else {
            scale_min_k4(group, blk + 4, s0, m0);
            scale_min_k4(group + 1, blk + 4, s1, m1);
        }
        const uint32_t q = ((const uint32_t*) (blk + (Q5 ? 48 : 16)))[lane];
        uint32_t w0 = q & LO4, w1 = (q >> 4) & LO4;
        if constexpr (Q5) {
            const uint32_t h = ((const uint32_t*) (blk + 16))[word];
            // 移到对应字节的 bit 4，再去掉其他位。
            const uint32_t hi = (h >> group) << 4;
            w0 |= hi & HI1;
            w1 |= (hi >> 1) & HI1;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const Q8_1Block* a = x + t * nx + b * 8 + group;
            const int i0 = s0 * __dp4a((int) w0, a[0].qs[word], 0);
            const int i1 = s1 * __dp4a((int) w1, a[1].qs[word], 0);
            const float dot = __fmaf_rn(a[1].d, (float) i1, a[0].d * i0);
            const float mins = __fmaf_rn(a[1].s, (float) m1, a[0].s * m0);
            sum[t] += __fmaf_rn(-dm, mins, d * dot);
        }
    }
}

// R 行版 dp_q45_K（part = 0, wpr = 1）：外层超块、内层行，读彼此独立；sum[rr][t] 的累加顺序与单行版一致。
template <int T, bool Q5, int R>
__device__ __forceinline__ void dp_q45_K_rows(const uint8_t* const (&rows)[R], const Q8_1Block* x, int nx, int lane,
                                             float (&sum)[R][T]) {
    const int group = 2 * (lane / 8), word = lane & 7;
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI1 = 0x10101010u;
    constexpr int BB = Q5 ? 176 : 144;
#pragma unroll 2
    for (int b = 0; b < nx / 8; ++b) {
        uint32_t qv[R], hv[R]; uint16_t dv[R], mv[R]; uint32_t sc0[R], sc1[R], sc2[R];
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {   // 先把 R 行的原始字节全部读进寄存器
            const uint8_t* blk = rows[rr] + b * BB;
            const uint4 hdr = *(const uint4*) blk;   // d, dmin, scales[12]（块 16B 对齐）
            dv[rr] = (uint16_t) (hdr.x & 0xffff); mv[rr] = (uint16_t) (hdr.x >> 16);
            sc0[rr] = hdr.y; sc1[rr] = hdr.z; sc2[rr] = hdr.w;
            qv[rr] = ((const uint32_t*) (blk + (Q5 ? 48 : 16)))[lane];
            if constexpr (Q5) hv[rr] = ((const uint32_t*) (blk + 16))[word];
        }
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            uint8_t sc[12];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sc[i] = (uint8_t) (sc0[rr] >> (8 * i)); sc[4 + i] = (uint8_t) (sc1[rr] >> (8 * i)); sc[8 + i] = (uint8_t) (sc2[rr] >> (8 * i));
            }
            const float d = h2f(dv[rr]);
            const float dm = h2f(mv[rr]) * 0.125f;
            int s0, m0, s1, m1;
            scale_min_k4(group, sc, s0, m0);
            scale_min_k4(group + 1, sc, s1, m1);
            const uint32_t q = qv[rr];
            uint32_t w0 = q & LO4, w1 = (q >> 4) & LO4;
            if constexpr (Q5) {
                const uint32_t hi = (hv[rr] >> group) << 4;
                w0 |= hi & HI1;
                w1 |= (hi >> 1) & HI1;
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const Q8_1Block* a = x + t * nx + b * 8 + group;
                const int i0 = s0 * __dp4a((int) w0, a[0].qs[word], 0);
                const int i1 = s1 * __dp4a((int) w1, a[1].qs[word], 0);
                const float dot = __fmaf_rn(a[1].d, (float) i1, a[0].d * i0);
                const float mins = __fmaf_rn(a[1].s, (float) m1, a[0].s * m0);
                sum[rr][t] += __fmaf_rn(-dm, mins, d * dot);
            }
        }
    }
}

// 多行 K-quant job：本 warp 负责 rbase..rbase+R-1 行，自己做归约与写出（与单行版尾部相同的运算）
template <int T, bool Q5, int R>
__device__ __forceinline__ void kq_rows(const Gemv2Args& j, int rbase, int nrows, int lane) {
    const GemvArgs& a = j.a;
    const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
    const uint8_t* base = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) a.r0 * a.w.row_bytes;
    const uint8_t* rows[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) rows[rr] = base + (size_t) (rbase + rr < nrows ? rbase + rr : rbase) * a.w.row_bytes;
    float sum[R][T] = {};
    dp_q45_K_rows<T, Q5, R>(rows, j.qx, a.w.in / 32, lane, sum);
    const size_t stride = j.y_stride ? j.y_stride : nrows;
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = warp_sum(sum[rr][t]);
            if (lane != 0 || rbase + rr >= nrows) continue;
            if (a.y_scale) s = __fmul_rn(s, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
            float& y = a.y[t * stride + rbase + rr];
            if (a.mode == 0) y = s; else y += s;
        }
    }
}

// 超块在外、行在内（ncu：停顿主因是 L1TEX 读等待，激活每行重读、超块头 3–4 次标量读）：
// 本 lane 的激活每个超块只读一次进寄存器，在 R 行间复用；超块头一次 16B 读。每行累加顺序与 dp_q45_K 相同 -> 逐位一致。
template <int T, bool Q5, int R>
__device__ __forceinline__ void kq_bouter(const Gemv2Args& j, int rbase, int nr, int lane) {
    const GemvArgs& a = j.a;
    const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
    const uint8_t* base = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) a.r0 * a.w.row_bytes;
    const int nx = a.w.in / 32, nsb = nx / 8;
    const int group = 2 * (lane / 8), word = lane & 7;
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI1 = 0x10101010u;
    constexpr int BB = Q5 ? 176 : 144;
    const int nrow = min(R, nr - rbase);
    const uint8_t* rows[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) rows[rr] = base + (size_t) (rbase + min(rr, nrow - 1)) * a.w.row_bytes;
#ifdef Q4D_KQ_PREFETCH   // 实测更慢（22 -> 25 µs），默认关
    {   // ncu：DRAM 只用了 ~27%，停顿在等权重读（每轮只在途一个超块）。先把本 warp 的 R 行整段预取进 L2（不占寄存器）
        const char* p0 = (const char*) rows[0];
        const int lines = (int) ((size_t) nrow * a.w.row_bytes + 127) / 128;
        for (int i = lane; i < lines; i += 32) asm volatile("prefetch.global.L2 [%0];" :: "l"(p0 + (size_t) i * 128));
    }
#endif
    float sum[R][T] = {};
#pragma unroll 1
    for (int b = 0; b < nsb; ++b) {
        int xq0[T], xq1[T]; float xd0[T], xd1[T], xs0[T], xs1[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const Q8_1Block* x = j.qx + t * nx + b * 8 + group;
            xq0[t] = x[0].qs[word]; xq1[t] = x[1].qs[word];
            xd0[t] = x[0].d; xd1[t] = x[1].d; xs0[t] = x[0].s; xs1[t] = x[1].s;
        }
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            const uint8_t* blk = rows[rr] + b * BB;
            const uint4 hdr = *(const uint4*) blk;
            const uint32_t q = ((const uint32_t*) (blk + (Q5 ? 48 : 16)))[lane];
            uint32_t hq = 0;
            if constexpr (Q5) hq = ((const uint32_t*) (blk + 16))[word];
            uint8_t sc[12];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sc[i] = (uint8_t) (hdr.y >> (8 * i)); sc[4 + i] = (uint8_t) (hdr.z >> (8 * i)); sc[8 + i] = (uint8_t) (hdr.w >> (8 * i));
            }
            const float d = h2f((uint16_t) (hdr.x & 0xffff));
            const float dm = h2f((uint16_t) (hdr.x >> 16)) * 0.125f;
            int s0, m0, s1, m1;
            scale_min_k4(group, sc, s0, m0);
            scale_min_k4(group + 1, sc, s1, m1);
            uint32_t w0 = q & LO4, w1 = (q >> 4) & LO4;
            if constexpr (Q5) {
                const uint32_t hi = (hq >> group) << 4;
                w0 |= hi & HI1;
                w1 |= (hi >> 1) & HI1;
            }
#ifdef Q4D_KQ_LOADONLY   // 上界实验：只读不算
            sum[rr][0] += __int_as_float((int) (q ^ hq ^ hdr.x ^ hdr.y)) * 1e-30f;
            (void) w0; (void) w1; (void) s0; (void) s1; (void) m0; (void) m1; (void) d; (void) dm;
#else
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int i0 = s0 * __dp4a((int) w0, xq0[t], 0);
                const int i1 = s1 * __dp4a((int) w1, xq1[t], 0);
                const float dot = __fmaf_rn(xd1[t], (float) i1, xd0[t] * i0);
                const float mins = __fmaf_rn(xs1[t], (float) m1, xs0[t] * m0);
                sum[rr][t] += __fmaf_rn(-dm, mins, d * dot);
            }
#endif
        }
    }
    const size_t stride = j.y_stride ? j.y_stride : nr;
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = warp_sum(sum[rr][t]);
            if (lane != 0 || rr >= nrow) continue;
            if (a.y_scale) v = __fmul_rn(v, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
            float& y = a.y[t * stride + rbase + rr];
            if (a.mode == 0) y = v; else y += v;
        }
    }
}

template <int T>
__device__ __forceinline__ void dp_q6_K(const uint8_t* row, const Q8_1Block* x, int nx,
                                       int lane, int part, int wpr, float (&sum)[T]) {
    // 每 warp 一个 256 元素超块。每 lane 读 4 个 ql 字节，算 4 低 + 4 高。
    const int word = lane & 7, half = lane / 16, pair = (lane / 8) & 1;
    const int group = 4 * half + pair;
    const int scale = 8 * half + 2 * pair + word / 4;  // 每 16 元素一个有符号 scale
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI2 = 0x30303030u;
    for (int b = part; b < nx / 8; b += wpr) {
        const uint8_t* blk = row + b * 210;
        const uint32_t ql = load_word_u16(blk + 4 * lane);
        const uint32_t qh = load_word_u16(blk + 128 + half * 32 + 4 * word) >> (2 * pair);
        const int w0 = (int) __vsub4((ql & LO4) | ((qh << 4) & HI2), 0x20202020u);
        const int w1 = (int) __vsub4(((ql >> 4) & LO4) | (qh & HI2), 0x20202020u);
        const int8_t* sc = (const int8_t*) (blk + 192);
        const int s0 = sc[scale], s1 = sc[scale + 4];
        const float d = h2f(*(const uint16_t*) (blk + 208));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const Q8_1Block* a = x + t * nx + b * 8 + group;
            const int i0 = s0 * __dp4a(w0, a[0].qs[word], 0);
            const int i1 = s1 * __dp4a(w1, a[2].qs[word], 0);
            const float dot = __fmaf_rn(a[2].d, (float) i1, a[0].d * i0);
            sum[t] = __fmaf_rn(d, dot, sum[t]);
        }
    }
}

#ifndef Q4D_GEMV2_MINB
#define Q4D_GEMV2_MINB 8   // 压寄存器提高驻留 warp 数（sm_120 上实测 56–64 寄存器）；实测比不加快 2–4%
#endif
template <int T>
__global__ void __launch_bounds__(32 * GEMV_WARPS, Q4D_GEMV2_MINB) k_gemv2(const __grid_constant__ Gemv2Args single,
                                                         const Gemv2Args* jobs, int n_jobs) {
    int block = blockIdx.x;
    int job = 0;
    // 用 job 的块前缀定位 CTA，大小相差很大时也没有空网格。
    // job 不多时先并行把各 job 的 block0 读进 smem 再二分，避免一串相互依赖的全局读。
    constexpr int SJ = 128;
    __shared__ int sb0[SJ];
    if (jobs && n_jobs <= SJ) {
        for (int i = threadIdx.x; i < n_jobs; i += blockDim.x) sb0[i] = jobs[i].block0;
        __syncthreads();
        for (int end = n_jobs; job + 1 < end;) {
            const int mid = job + (end - job) / 2;
            if (sb0[mid] <= block) job = mid;
            else end = mid;
        }
    } else {
        for (int end = n_jobs; job + 1 < end;) {
            const int mid = job + (end - job) / 2;
            if (jobs[mid].block0 <= block) job = mid;
            else end = mid;
        }
    }
    const Gemv2Args& j = jobs ? jobs[job] : single;
    if (jobs) block -= j.block0;
    const GemvArgs& a = j.a;
    // PDL：job 表与稠密权重是静态的，等上游之前先把本块要读的权重行预取进 L2；mat_ids / qx / y / y_scale 都在 wait 之后读
    if (!a.mat_ids) {
        const int wpr0 = gemv2_wpr(a.w.type, a.w.in), rpw0 = gemv2_rpw(a.w.type, a.w.in);
        const int rows_pb = GEMV_WARPS / wpr0 * rpw0;
        const int nr0 = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
        const int r0 = block * rows_pb;
        if (r0 < nr0) {
            const int n = min(rows_pb, nr0 - r0);
            const char* p = (const char*) (a.w.p + (size_t) a.mat * a.w.mat_bytes + (size_t) (a.r0 + r0) * a.w.row_bytes);
            const size_t bytes = (size_t) n * a.w.row_bytes;
            for (size_t o = (size_t) threadIdx.x * 128; o < bytes; o += (size_t) blockDim.x * 128)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(p + o));
        }
    }
    pdl_sync();
    if (j.skip_neg && a.mat_ids[a.mat_slot] < 0) return;   // 未用的专家槽（M3 并集表），整块退出
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int wpr = gemv2_wpr(a.w.type, a.w.in), rpb = GEMV_WARPS / wpr;
#if Q4D_RPW > 1
    if (const int R = gemv2_rpw(a.w.type, a.w.in); R > 1) {   // 多行 K-quant（wpr == 1）
        const int nr = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
        const int rbase = (block * GEMV_WARPS + warp) * R;
        if (rbase >= nr) return;
        const bool q5 = a.w.type == WType::Q5_K;
#ifdef Q4D_KQ_BOUTER   // 超块在外版：逐位相同但实测不更快（ncu 分析见 docs/attempts/expert-gemv-ncu.md），默认不用
        if (R == 4) { if (q5) kq_bouter<T, true, 4>(j, rbase, nr, lane); else kq_bouter<T, false, 4>(j, rbase, nr, lane); }
        else { if (q5) kq_bouter<T, true, 2>(j, rbase, nr, lane); else kq_bouter<T, false, 2>(j, rbase, nr, lane); }
#elif defined(Q4D_RPW_UNROLL)
        if (R == 4) { if (q5) kq_rows<T, true, 4>(j, rbase, nr, lane); else kq_rows<T, false, 4>(j, rbase, nr, lane); }
        else { if (q5) kq_rows<T, true, 2>(j, rbase, nr, lane); else kq_rows<T, false, 2>(j, rbase, nr, lane); }
#else
        // 逐行循环（不展开）：寄存器与单行版相同，序言（定位 job、读 mat_ids）摊到 R 行上
        const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
        const uint8_t* base = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) a.r0 * a.w.row_bytes;
        const size_t stride = j.y_stride ? j.y_stride : nr;
        const int nx = a.w.in / 32;
#pragma unroll 1
        for (int rr = 0; rr < R && rbase + rr < nr; ++rr) {
            float sum[T] = {};
            const uint8_t* row = base + (size_t) (rbase + rr) * a.w.row_bytes;
            if (q5) dp_q45_K<T, true>(row, j.qx, nx, lane, 0, 1, sum);
            else dp_q45_K<T, false>(row, j.qx, nx, lane, 0, 1, sum);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = warp_sum(sum[t]);
                if (lane != 0) continue;
                if (a.y_scale) v = __fmul_rn(v, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
                float& y = a.y[t * stride + rbase + rr];
                if (a.mode == 0) y = v; else y += v;
            }
        }
#endif
        return;
    }
#endif
    const int r = block * rpb + warp / wpr, part = warp % wpr;
    const int nrows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    const int nx = a.w.in / 32;
    __shared__ float red[T][GEMV_WARPS], hc[T * HC];

    const bool hcnorm = a.w.type == WType::Q8_0 && a.xmode == XM_HCNORM;
    if (hcnorm) {
        if (threadIdx.x < T * HC) {
            const int t = threadIdx.x / HC, route = threadIdx.x % HC;
            hc[threadIdx.x] = hc_rms_scale(a.x3 + t * j.x3_stride, route);
        }
        __syncthreads();
    }

    float sum[T] = {};
    if (r < nrows) {
        const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
        const uint8_t* row = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) (a.r0 + r) * a.w.row_bytes;
        switch (a.w.type) {
        case WType::Q8_0:
            if (hcnorm) dp_q8_0<T, true>(row, j.qx, nx, lane, part, wpr, hc, sum);
            else dp_q8_0<T, false>(row, j.qx, nx, lane, part, wpr, hc, sum);
            break;
        case WType::Q4_K: dp_q45_K<T, false>(row, j.qx, nx, lane, part, wpr, sum); break;
        case WType::Q5_K: dp_q45_K<T, true>(row, j.qx, nx, lane, part, wpr, sum); break;
        case WType::Q6_K: dp_q6_K(row, j.qx, nx, lane, part, wpr, sum); break;
        default:
#pragma unroll
            for (int t = 0; t < T; ++t) {
                sum[t] = row_dot_float(row, a.w.type, a.w.in, a.x + (size_t) t * a.w.in, lane, part, wpr);
            }
            break;
        }
        // T 只控制列循环，列内的 block 划分和 FP32 归约顺序固定。
#pragma unroll
        for (int t = 0; t < T; ++t) {
            sum[t] = warp_sum(sum[t]);
        }
    }
    if (wpr > 1) {
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < T; ++t) red[t][warp] = sum[t];
        }
        __syncthreads();
    }
    if (r >= nrows || lane != 0 || part != 0) return;
    const size_t stride = j.y_stride ? j.y_stride : nrows;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float s = sum[t];
        for (int p = 1; p < wpr; ++p) s += red[t][warp + p];
        if (a.y_scale) s = __fmul_rn(s, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
        float& y = a.y[t * stride + r];
        if (a.mode == 0) y = s; else y += s;
    }
}

// 一个 CTA 只解一次路由，随后在同一矩阵上流水处理连续的整行。
__device__ __forceinline__ unsigned sm_addr(const void* p) {
    return (unsigned) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void expert_copy(void* dst, const void* src, int bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(sm_addr(dst)), "l"(src), "r"(bytes), "r"(sm_addr(bar)) : "memory");
}

// ---- 融合用：与 kernels.cu 的 silu / block_sum / block_max / quant_warp_q8_1 / k_router 运算序列完全相同的副本
__device__ __forceinline__ float fu_silu(float x) { return x / (1.f + expf(-x)); }
__device__ float fu_block_sum(float v) {
    __shared__ float sh[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; ++i) t += sh[i];
    return t;
}
__device__ float fu_block_max(float v) {
    __shared__ float sh[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float t = -INFINITY;
    for (int i = 0; i < nw; ++i) t = fmaxf(t, sh[i]);
    return t;
}
__device__ __forceinline__ void fu_quant_warp_q8_1(float v, Q8_1Block* out) {
    const int lane = threadIdx.x & 31;
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = __fdiv_rn(amax, 127.f);
    const int q = d == 0.f ? 0 : (int) roundf(__fdiv_rn(v, d));
    reinterpret_cast<unsigned char*>(out->qs)[lane] = (unsigned char) q;
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) { out->d = d; out->s = d * sum; }
}
// 块内路由（blockDim = 256 = N_EXPERT），结果放 smem：sid[8]、sw[8]（已归一化）
__device__ void fu_router(const float* l, int* sid, float* sw) {
    __shared__ float p[N_EXPERT];
    __shared__ int taken[N_EXPERT];
    __shared__ float bv[8]; __shared__ int bi[8];
    const int e = threadIdx.x;
    const float mx = fu_block_max(l[e]);
    const float ex = expf(l[e] - mx);
    const float sum = fu_block_sum(ex);
    p[e] = ex / sum; taken[e] = 0;
    __syncthreads();
    float ws = 0.f;
    for (int k = 0; k < TOPK; ++k) {
        float v = taken[e] ? -INFINITY : p[e]; int id = e;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, off); const int oi = __shfl_xor_sync(0xffffffffu, id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if ((e & 31) == 0) { bv[e >> 5] = v; bi[e >> 5] = id; }
        __syncthreads();
        if (e == 0) {
            float b = bv[0]; int ib = bi[0];
            for (int i = 1; i < 8; ++i) if (bv[i] > b || (bv[i] == b && bi[i] < ib)) { b = bv[i]; ib = bi[i]; }
            sid[k] = ib; sw[k] = b; taken[ib] = 1; ws += b;
        }
        __syncthreads();
    }
    if (e == 0) {
        const float s = fmaxf(ws, 6.103515625e-05f);
        for (int k = 0; k < TOPK; ++k) sw[k] /= s;
    }
    __syncthreads();
}

// KT：路由专家的权重格式（4 = Q4_K，5 = Q5_K，6 = Q6_K）。UD 量化各层不同：gate/up 有 Q4_K/Q5_K，down 有 Q5_K/Q6_K
__host__ __device__ constexpr int expert_rb(bool down, int kt) {
    return down ? (kt == 6 ? 420 : 352) : (kt == 5 ? 1408 : 1152);
}

struct alignas(16) ExpertUpX {
    int2 q[32];   // one pair of DP4A inputs per lane
    float4 ds[4]; // d0, d1, s0, s1, broadcast to each group of eight lanes
};
static_assert(sizeof(ExpertUpX) == 8 * sizeof(Q8_1Block));

template <int T>
__device__ __forceinline__ void expert_pack_up(const Q8_1Block* src, ExpertUpX* dst, int warp, int lane, int nh, const int (&rmap)[T]) {
    const int group = lane / 8, word = lane & 7;
#pragma unroll
    for (int t = 0; t < T; ++t) {   // 只打包命中的行，压缩到 0..nh-1
        if (t >= nh) break;
        const Q8_1Block* x = src + rmap[t] * 64 + warp * 8;
        ExpertUpX& a = dst[t * 8 + warp];
        a.q[lane] = make_int2(x[2 * group].qs[word], x[2 * group + 1].qs[word]);
        if (lane < 4) {
            const Q8_1Block* pair = x + 2 * lane;
            a.ds[lane] = make_float4(pair[0].d, pair[1].d, pair[0].s, pair[1].s);
        }
    }
}

struct ExpertLaneX {
    int2 q;
    float4 ds;
};

template <int T, int KT>
__device__ __forceinline__ void expert_cache_down(const Q8_1Block* x, int lane, ExpertLaneX (&cache)[2][T], const int (&rmap)[T]) {
    constexpr int NEXT = KT == 6 ? 2 : 1;
    const int group = KT == 6 ? 4 * (lane / 16) + ((lane / 8) & 1) : 2 * (lane / 8);
    const int word = lane & 7;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const Q8_1Block* a = x + rmap[t] * 16 + b * 8 + group;   // 第 t 个命中行（未命中的槽位缓存不会被读）
            cache[b][t].q = make_int2(a[0].qs[word], a[NEXT].qs[word]);
            if constexpr (KT == 6) {
                cache[b][t].ds = make_float4(a[0].d, a[NEXT].d, 0.f, 0.f);
            } else {
                cache[b][t].ds = make_float4(a[0].d, a[NEXT].d, a[0].s, a[NEXT].s);
            }
        }
    }
}

template <int T, bool DOWN, int KT>
__device__ __forceinline__ void dp_expert_v3(const uint8_t* row, const ExpertUpX* packed, int lane,
                                             const ExpertLaneX (&cache)[2][T], float (&sum)[T], int nh = T) {
    constexpr int BLOCK_BYTES = KT == 6 ? 210 : (KT == 5 ? 176 : 144);
    constexpr uint32_t LO4 = 0x0f0f0f0fu;
    const int word = lane & 7, group = lane / 8;
    // Select two scale bytes and two min bytes from the 16-byte weight header.
    const unsigned pair_sel = 0x5410 + 0x2222 * (group & 1);
#pragma unroll 2
    for (int b = 0; b < (DOWN ? 2 : 8); ++b) {
        const uint8_t* blk = row + b * BLOCK_BYTES;
        int w0, w1, s0, s1, m0, m1;
        float d, dm;
        if constexpr (KT == 6) {
            const int half = lane / 16, pair = group & 1;
            const int scale = 8 * half + 2 * pair + word / 4;
            const uint8_t* lo = blk + 4 * lane;
            const uint8_t* hi = blk + 128 + half * 32 + 4 * word;
            // The first superblock of a down row is 4-byte aligned; the second is 2-byte aligned.
            const uint32_t ql = b == 0 ? *reinterpret_cast<const uint32_t*>(lo) : load_word_u16(lo);
            const uint32_t qh = (b == 0 ? *reinterpret_cast<const uint32_t*>(hi) : load_word_u16(hi)) >> (2 * pair);
            const uint32_t q0 = (ql & LO4) | ((qh << 4) & 0x30303030u);
            const uint32_t q1 = ((ql >> 4) & LO4) | (qh & 0x30303030u);
            // The guard bit prevents byte-to-byte borrows when subtracting 32.
            w0 = (int) (((q0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            w1 = (int) (((q1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            s0 = sc[scale]; s1 = sc[scale + 4];
            d = h2f(*reinterpret_cast<const uint16_t*>(blk + 208));
        } else {
            const uint4 hdr = *reinterpret_cast<const uint4*>(blk);
            const uint32_t low = __byte_perm(hdr.y, hdr.z, pair_sel);
            // Reuse the selector for hdr.w, including the copy in the high halfword.
            const uint32_t high = __byte_perm(hdr.w, hdr.w, pair_sel);
            const uint32_t upper = ((low >> 2) & 0x30303030u)
                                 | (high & 0x00000f0fu) | ((high >> 4) & 0x0f0f0000u);
            const uint32_t sm = group < 2 ? low & 0x3f3f3f3fu : upper;
            s0 = sm & 255; s1 = (sm >> 8) & 255;
            m0 = (sm >> 16) & 255; m1 = sm >> 24;
            d = h2f((uint16_t) hdr.x);
            dm = h2f((uint16_t) (hdr.x >> 16)) * 0.125f;
            const uint32_t q = reinterpret_cast<const uint32_t*>(blk + (KT == 5 ? 48 : 16))[lane];
            uint32_t q0 = q & LO4, q1 = (q >> 4) & LO4;
            if constexpr (KT == 5) {
                const uint32_t h = reinterpret_cast<const uint32_t*>(blk + 16)[word];
                const uint32_t hi = (h >> (2 * group)) << 4;
                q0 |= hi & 0x10101010u;
                q1 |= (hi >> 1) & 0x10101010u;
            }
            w0 = (int) q0; w1 = (int) q1;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t >= nh) break;   // 只算命中的行（nh 对整个 warp 相同，无分歧）
            ExpertLaneX a;
            if constexpr (DOWN) a = cache[b][t];
            else {
                const ExpertUpX& x = packed[t * 8 + b];
                a.q = x.q[lane];   // LDS.64
                a.ds = x.ds[group]; // LDS.128, broadcast within each group
            }
            const int i0 = s0 * __dp4a(w0, a.q.x, 0);
            const int i1 = s1 * __dp4a(w1, a.q.y, 0);
            const float dot = __fmaf_rn(a.ds.y, (float) i1, a.ds.x * i0);
            if constexpr (KT == 6) sum[t] = __fmaf_rn(d, dot, sum[t]);
            else {
                const float mins = __fmaf_rn(a.ds.w, (float) m1, a.ds.z * m0);
                sum[t] += __fmaf_rn(-dm, mins, d * dot);
            }
        }
    }
}

template <int T, bool DOWN, bool SHARED, int KT, bool V3 = false>
__device__ __forceinline__ void expert_stripe(const Gemv2Args& j, int stripe, int stripes,
                                            uint8_t* buf, uint64_t* bar, float red[][8], int mat_override = -2) {
    constexpr int NX = DOWN ? 16 : 64;
    constexpr int ROWS = DOWN ? 2048 : 512;
    constexpr int WPR = SHARED && !DOWN ? 2 : 1;
    constexpr int RB = SHARED ? NX * 34 : expert_rb(DOWN, KT);
    constexpr int TILE = SHARED ? 8 / WPR : (DOWN ? 16 : 8);
    constexpr int BYTES = TILE * RB;
    constexpr bool PACK_UP = V3 && !SHARED && !DOWN;
    constexpr bool CACHE_DOWN = V3 && !SHARED && DOWN;
    const GemvArgs& a = j.a;
    const int mat = mat_override != -2 ? mat_override : (a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat);
    if (j.skip_neg && mat < 0) return;
    int nh = T, rmap[T];
#pragma unroll
    for (int t = 0; t < T; ++t) rmap[t] = t;
    if constexpr (V3 && !SHARED) {
        if (j.umap) {   // 命中掩码：umap 的 T*8 项里等于本槽的行（ballot，每个 warp 各算一遍，无需同步）
            const int ln = threadIdx.x % 32;
            const unsigned hit = __ballot_sync(0xffffffffu, ln < T * 8 && j.umap[ln < T * 8 ? ln : 0] == a.mat_slot);
            unsigned rm = 0;
#pragma unroll
            for (int t = 0; t < T; ++t) rm |= (((hit >> (8 * t)) & 0xffu) != 0u) << t;
            nh = __popc(rm);
#pragma unroll
            for (int t = 0; t < T; ++t) rmap[t] = t < nh ? (int) __fns(rm, 0, t + 1) : t;   // 第 t 个命中行（静态下标，留在寄存器）
        }
    }
    const int first = stripe * (ROWS / TILE) / stripes;
    const int count = (stripe + 1) * (ROWS / TILE) / stripes - first;
    const uint8_t* src = a.w.p + (size_t) mat * a.w.mat_bytes + first * BYTES;
    auto* x = reinterpret_cast<Q8_1Block*>(buf + 2 * BYTES);
    auto* packed = reinterpret_cast<ExpertUpX*>(buf + 2 * BYTES);
    ExpertLaneX cache[2][T];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    // 融合 swiglu：在 smem 里直接生成 q8_1 输入（与 k_swiglu + quant_warp_q8_1 逐位相同），不再从全局搬 qx
    const bool fused = DOWN && j.sg;
    if (DOWN && fused) {
        for (int idx = warp; idx < T * NX; idx += 8) {
            const int t = idx / NX, b = idx % NX;
            const int i = t * (NX * 32) + b * 32 + lane;
            const float v = fu_silu(j.sg[i]) * j.su[i];
            fu_quant_warp_q8_1(v, &x[t * NX + b]);
        }
        __syncthreads();
    }
    // 先投两笔权重搬运；第一阶段同时等 qx。后续复用同一槽前所有读者都已离开。
    for (int i = 0; i <= count; ++i) {
        const int s = i & 1;
        if (i < count && threadIdx.x == 0) {
            const int xb = (!PACK_UP && i == 0 && !fused) ? T * NX * sizeof(Q8_1Block) : 0;
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                         :: "r"(sm_addr(bar + s)), "r"(BYTES + xb) : "memory");
            expert_copy(buf + s * BYTES, src + i * BYTES, BYTES, bar + s);
            if (xb) expert_copy(x, j.qx, xb, bar + s);
        }
        if constexpr (PACK_UP) { // Pack activations while the first weight tile is in flight.
            if (i == 0) {
                expert_pack_up<T>(j.qx, packed, warp, lane, nh, rmap);
                __syncthreads();
            }
        }
        // i=1 时开始消费 tile 0，使下一笔搬运和当前计算重叠。
        const int tile = i - 1;
        if (tile < 0) continue;
        const int slot = tile & 1;
        asm volatile("{ .reg .pred p; Lwait: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;"
                     " @!p bra Lwait; }" :: "r"(sm_addr(bar + slot)), "r"((tile / 2) & 1) : "memory");
        if constexpr (CACHE_DOWN) {
            if (tile == 0) expert_cache_down<T, KT>(x, lane, cache, rmap);
        }
#pragma unroll 1
        for (int base = 0; base < TILE; base += 8 / WPR) {
            const int r = base + warp / WPR;
            const uint8_t* row = buf + slot * BYTES + r * RB;
            float sum[T] = {};
            if constexpr (SHARED) dp_q8_0<T, false>(row, x, NX, lane, warp % WPR, WPR, nullptr, sum);
            else if constexpr (V3) dp_expert_v3<T, DOWN, KT>(row, packed, lane, cache, sum, nh);
            else if constexpr (KT == 6) dp_q6_K<T>(row, x, NX, lane, 0, 1, sum);
            else dp_q45_K<T, KT == 5, true>(row, x, NX, lane, 0, 1, sum);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                sum[t] = warp_sum(sum[t]);
                if constexpr (WPR == 2) {
                    if (lane == 0) red[t][warp] = sum[t];
                }
            }
            if constexpr (WPR == 2) __syncthreads();
            if (lane == 0 && warp % WPR == 0) {
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    if (t >= nh) break;
                    const int tr = rmap[t];   // 压缩下标 -> 原行号
                    float v = sum[t];
                    if constexpr (WPR == 2) v += red[t][warp + 1];
                    if (a.y_scale) v = __fmul_rn(v, a.y_scale[tr * j.y_scale_stride + a.y_scale_idx]);
                    a.y[tr * (j.y_stride ? j.y_stride : ROWS) + (first + tile) * TILE + r] = v;
                }
            }
        }
        if (tile + 1 < count) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
        }
    }
}

// Q5_K down keeps 12 activation registers per token live across tile iterations.
template <int T, bool DOWN, int KT, bool V3 = false>
__global__ void __launch_bounds__(256, (V3 && DOWN && KT == 5 && T == 4) ? 3 : 4)
k_expert_gemv(ExpertGemvPlan p, const Gemv2Args* jobs) {
    extern __shared__ __align__(128) uint8_t buf[];
    __shared__ uint64_t bar[2];
    __shared__ float red[T][8];
    const int kblocks = p.routed * p.stripes, dense_stripes = 2 * p.stripes;
    const int block = blockIdx.x;
    const bool routed = block < kblocks;
    const int job = routed ? block / p.stripes : p.routed + (block - kblocks) / dense_stripes;
    const Gemv2Args& j = jobs[job];
    if (threadIdx.x < 2) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sm_addr(bar + threadIdx.x)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    // P3b：共享专家的权重不依赖路由结果 -> 在等上游之前把本块条带预取进 L2（只发请求，不占资源）
    static constexpr bool kPrefetchShared = true;
    if (kPrefetchShared && !DOWN && T == 1 && !routed && job < p.routed + p.shared && p.pf_shared) {   // 实测只对 T=1 gate/up 有利（11.9 → 11.3 µs/层），T≥2 与 down 略慢
        constexpr int NXs = DOWN ? 16 : 64, ROWSs = DOWN ? 2048 : 512, WPRs = !DOWN ? 2 : 1, TILEs = 8 / WPRs;
        constexpr int BYTESs = TILEs * NXs * 34;
        const int stripe = (block - kblocks) % dense_stripes;
        const int first = stripe * (ROWSs / TILEs) / dense_stripes, count = (stripe + 1) * (ROWSs / TILEs) / dense_stripes - first;
        const char* src = (const char*) (j.a.w.p + (size_t) j.a.mat * j.a.w.mat_bytes) + (size_t) first * BYTESs;
        for (int o = threadIdx.x * 128; o < count * BYTESs; o += 256 * 128) asm volatile("prefetch.global.L2 [%0];" :: "l"(src + o));
    }
    pdl_sync();
    if constexpr (!DOWN && T == 1) {
        if (p.rl && routed) {   // 融合路由：每个路由 CTA 自算 top-8；块 0 写回供 down / combine 用
            __shared__ int sid[8]; __shared__ float sw[8];
            fu_router(p.rl, sid, sw);
            if (block == 0 && threadIdx.x < TOPK) { p.ids_out[threadIdx.x] = sid[threadIdx.x]; p.rw_out[threadIdx.x] = sw[threadIdx.x]; }
            expert_stripe<T, DOWN, false, KT>(j, block % p.stripes, p.stripes, buf, bar, red, sid[j.a.mat_slot]);
            return;
        }
    }
    if (routed) {
        expert_stripe<T, DOWN, false, KT, V3>(j, block % p.stripes, p.stripes, buf, bar, red);
    } else if (job < p.routed + p.shared) {
        expert_stripe<T, DOWN, true, KT>(j, (block - kblocks) % dense_stripes, dense_stripes, buf, bar, red);
    } else {
        // gate_inp_sh：沿用两个 warp 的 FP32 点积和归约。
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        if (warp < 2) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = row_dot_float(j.a.w.p, WType::F32, 2048, j.a.x + t * 2048, lane, warp, 2);
                v = warp_sum(v);
                if (!lane) red[t][warp] = v;
            }
        }
        __syncthreads();
        if (!threadIdx.x) {
#pragma unroll
            for (int t = 0; t < T; ++t) j.a.y[t * (j.y_stride ? j.y_stride : 1)] = red[t][0] + red[t][1];
        }
    }
}

void launch_gemv2(const Gemv2Args& single, const Gemv2Args* jobs, int n_jobs, int blocks,
                  int tokens, cudaStream_t st) {
    if (blocks <= 0) return;
    const int threads = 32 * GEMV_WARPS;
    switch (tokens) {
    case 1: q4d_launch(k_gemv2<1>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 2: q4d_launch(k_gemv2<2>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 3: q4d_launch(k_gemv2<3>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 4: q4d_launch(k_gemv2<4>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 5: q4d_launch(k_gemv2<5>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 6: q4d_launch(k_gemv2<6>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 7: q4d_launch(k_gemv2<7>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 8: q4d_launch(k_gemv2<8>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    }
}

}  // namespace

ExpertGemvPlan make_expert_gemv_plan(const Gemv2Args* jobs, int n_jobs) {
    // 默认开启（2026-12-05 实测逐位相同且更快）；Q4D_EXPERT_GEMV=0 退回旧 gemv2_batch
    const char* enabled = std::getenv("Q4D_EXPERT_GEMV");
    if ((enabled && enabled[0] == '0') || n_jobs <= 0 || n_jobs > 2 * (6 * 8 + 1) + 1) return {};   // gate/up：2×(UMAX+1)+1，UMAX = 6 行 × 8
    ExpertGemvPlan p;
    p.down = jobs[0].a.w.in == 512;
    const int in = p.down ? 512 : 2048, out = p.down ? 2048 : 512;
    for (int i = 0; i < n_jobs; ++i) {
        const auto& j = jobs[i];
        const auto& a = j.a;
        const auto& w = a.w;
        if (!w.valid() || (uintptr_t(w.p) & 31) || (w.mat_bytes & 15) ||
            w.in != in || !a.y || a.xmode != XM_PLAIN || a.mode || a.r0 ||
            (a.nrows >= 0 && a.nrows != w.out)) return {};
        if (!p.down && w.type == WType::F32 && w.out == 1 && i == n_jobs - 1) {
            if (w.row_bytes != 8192 || a.mat_ids || a.mat || a.y_scale || j.skip_neg || !a.x) return {};
            p.scalar = 1;
        } else {
            if (w.out != out || !j.qx || (uintptr_t(j.qx) & 15)) return {};
            if (w.type == WType::Q8_0) {
                if (w.row_bytes & 15) return {};
                if (a.mat_ids || j.skip_neg || w.row_bytes != size_t(in / 32 * 34)) return {};
                ++p.shared;
            } else {
                const int kt = w.type == WType::Q4_K ? 4 : w.type == WType::Q5_K ? 5 : w.type == WType::Q6_K ? 6 : 0;
                const bool ok_t = p.down ? (kt == 5 || kt == 6) : (kt == 4 || kt == 5);
                if (p.shared || !a.mat_ids || !ok_t || (p.kt && p.kt != kt) || w.row_bytes != size_t(expert_rb(p.down, kt))) return {};
                p.kt = kt;
                ++p.routed;
            }
        }
    }
    if (!p.routed) return {};
    static const bool v3 = [] { const char* e = std::getenv("Q4D_EXPERT_V3"); return !e || e[0] != '0'; }();
    p.v3 = v3;
    static const bool pf = [] { const char* e = std::getenv("Q4D_EXPERT_PF"); return !e || e[0] != '0'; }();
    p.pf_shared = pf;
    if (p.down) {
        p.fuse_swiglu = moe_fuse_enabled();
        for (int i = 0; i < n_jobs; ++i) if (!jobs[i].sg || !jobs[i].su) p.fuse_swiglu = false;
    }
    int device, sms;
    Q4D_CK(cudaGetDevice(&device));
    Q4D_CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    // 并集常有空槽，按至多 16 个活跃专家估算网格；每槽至少留一条流水。
    const int cap = p.down ? 16 : 32;
    // 验证（并集表 ≥ 16 槽）按上限估算，保持按 T 裁剪任务表之前的条带数（实测更多更小的条带在 T=2 时慢约 60 µs）
    const int units = (p.routed >= 16 ? cap : (p.routed < cap ? p.routed : cap)) + 2 * p.shared;
    // 验证（并集表 ≥ 16 槽）条带数加倍：每个 SM 更多块、更多在途读取。实测验证 T=2/3/4 分别 −83/−150/−240 µs；T=1 解码无变化，保持 1 倍。
    static const float smul_env = [] { const char* e = std::getenv("Q4D_EXPERT_SMUL"); return e ? (float) std::atof(e) : 0.f; }();
    const float smul = smul_env > 0.f ? smul_env : (p.routed >= 16 ? 2.f : 1.f);
    const int stripes = (int) (smul * ((2 * sms + units / 2) / units));
    const int tiles = p.down ? 128 : 64;
    p.stripes = stripes < 1 ? 1 : (stripes > tiles ? tiles : stripes);
    return p;
}

bool moe_fuse_enabled() { const char* e = std::getenv("Q4D_FUSE"); return e && e[0] == '1'; }

void expert_plan_set_router(ExpertGemvPlan& p, const float* rl, int32_t* ids, float* rw) {
    if (!p.stripes || p.down || !moe_fuse_enabled()) return;
    p.rl = rl; p.ids_out = ids; p.rw_out = rw;
}

template <int T>
static void launch_expert(ExpertGemvPlan p, const Gemv2Args* jobs, cudaStream_t st) {
    const int blocks = p.stripes * (p.routed + 2 * p.shared) + p.scalar;
    const int bytes = 2 * (p.down ? 16 : 8) * expert_rb(p.down, p.kt) + T * (p.down ? 16 : 64) * sizeof(Q8_1Block);
    auto k = p.down ? (p.kt == 6 ? k_expert_gemv<T, true, 6> : k_expert_gemv<T, true, 5>)
                    : (p.kt == 5 ? k_expert_gemv<T, false, 5> : k_expert_gemv<T, false, 4>);
    if constexpr (T >= 2 && T <= 4) {
        if (p.v3) {
            k = p.down ? (p.kt == 6 ? k_expert_gemv<T, true, 6, true> : k_expert_gemv<T, true, 5, true>)
                       : (p.kt == 5 ? k_expert_gemv<T, false, 5, true> : k_expert_gemv<T, false, 4, true>);
        }
    }
    q4d_launch(k, blocks, 256, bytes, st, p, jobs);
}

void gemv2_expert_batch(ExpertGemvPlan plan, const Gemv2Args* jobs, int n_jobs, int blocks,
                        int tokens, cudaStream_t st) {
    if (plan.stripes && tokens >= 1 && tokens <= 6) {
        switch (tokens) {
        case 1: return launch_expert<1>(plan, jobs, st);
        case 2: return launch_expert<2>(plan, jobs, st);
        case 3: return launch_expert<3>(plan, jobs, st);
        case 4: return launch_expert<4>(plan, jobs, st);
        case 5: return launch_expert<5>(plan, jobs, st);
        case 6: return launch_expert<6>(plan, jobs, st);
        }
    }
    gemv2_batch(jobs, n_jobs, blocks, tokens, st);
}

void gemv2_quantize(const float* x, Q8_1Block* qx, int in, int tokens, cudaStream_t st) {
    if (in <= 0 || in % 32 || tokens <= 0 || tokens > 8) return;
    const int blocks = in / 32;
    const dim3 grid((blocks + GEMV_WARPS - 1) / GEMV_WARPS, tokens);
    q4d_launch(k_quantize_q8_1, grid, 32 * GEMV_WARPS, 0, st, x, qx, blocks);
}

int gemv2_blocks(const Gemv2Args& j) {
    const GemvArgs& a = j.a;
    const int rows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    const int rpb = GEMV_WARPS / gemv2_wpr(a.w.type, a.w.in) * gemv2_rpw(a.w.type, a.w.in);
    return rows > 0 ? (rows + rpb - 1) / rpb : 0;
}

void gemv2(const Gemv2Args& j, int tokens, cudaStream_t st) {
    launch_gemv2(j, nullptr, 0, gemv2_blocks(j), tokens, st);
}

void gemv2_batch(const Gemv2Args* d_jobs, int n_jobs, int total_blocks, int tokens, cudaStream_t st) {
    if (n_jobs > 0) launch_gemv2({}, d_jobs, n_jobs, total_blocks, tokens, st);
}

}  // namespace q4d
```
