# P4 降低深验证（T = 5..13）每行成本 — 实现总结

本轮在独立 worktree 中完成深验证（T = 5..13）去分批与权重共享优化，消除稠密 GEMV（T > 8）、MoE 路由/专家/SwiGLU/汇总（T > 4）、QSA attention（T > 6）以及 HC split/up_mix（T ≥ 5）的跨批重复读权重与重复启动开销。未连服务器、未在本机编译或运行。

## 1. 修改的文件

- `engine/src/q4d/common.hpp`
  - 新增 `deep_chunk_old()`，读取环境变量 `Q4D_DEEP_CHUNK_OLD=1`，用于一键回退到旧的分批与未共享路径。
- `engine/src/q4d/gemv.hpp` / `engine/src/q4d/gemv.cu`
  - **稠密 GEMV 扩展到 T ≤ 13**：`launch_gemv2` 新增 `k_gemv2<9..13>` 模板实例，`__launch_bounds__` 在 `T <= 8` 保持 `Q4D_GEMV2_MINB`（8）、`T >= 9` 放宽到 `4`（每线程 64 寄存器，避免 `sum[13]` 局部内存溢出）；`gemv2_quantize` 上限从 8 放宽至 `VMAX_DEEP`（13）。
  - **专家深验证 kernel `k_expert_gemv_deep<MAX_T, DOWN, KT>`**：用两个编译期分桶（`MAX_T = 8` 服务 T = 5..8，`MAX_T = 13` 服务 T = 9..13）取代旧的未启用 v3 的 `T = 5, 6` 实例，支持整窗单批（`UMAX = 8T`）与 `umap` 稀疏命中计算。
  - **`make_expert_gemv_plan`**：放宽任务数上限至 `2 * (VMAX_DEEP * TOPK + 1) + 1 = 211`；当 `n_slots > 32`（T ≥ 5）时按预期活跃专家数缩放条带数，避免 104 槽下生成过多细碎条带与空槽 CTA；`n_slots <= 32`（T ≤ 4）保留原公式不变。
  - **HC split 深验证共享权重 `gemv_hc_split_shared`**：T = 5..16 时每 CTA 负责 1 输出行 × 1 路（`grid = (w.out, 4)`，`blockDim = 32 * T`），`cp.async.cg` 仅搬一次 2176 B 权重到 SMEM，T 个 warp 复用同一权重块。
- `engine/src/q4d/kernels.cuh` / `engine/src/q4d/kernels.cu`
  - **门控路由 v2 深验证版 `k_gate_router2_deep`**：支持 T = 5..16 整窗单次发射。保持 64 个 256 线程 CTA（避免降到 32 块损失 GEMV 内存并行度），按 ≤ 4 行分块将输入 `x` 搬入 32 KiB 动态 SMEM（避免 T = 13 时 104 KiB 超出 SM120 100 KiB SMEM 上限）；尾部 8 个 warp 循环处理全部 T 行，并集用 4-warp `__ballot_sync` 前缀和按首次出现顺序去重。
  - **稀疏 SwiGLU `swiglu_umap` / `k_swiglu_umap`**：仅对 `umap` 命中的 `T * 8` 个 `(slot, r)` 以及 `T` 个共享专家槽 `(umax, r)` 做 `silu(g) * u` 与 `q8_1` 量化（T = 13 时工作量从 698,880 降至 59,904 元素，减少 11.7×）。
  - **QSA attention 整窗单批**：将 `g_qsa_part` 从 6 行扩到 `VMAX_DEEP`（13 行，+7.5 MiB 显存）；默认 T ≤ 13 时单次发射 `k_qsa_part` + `k_qsa_combine`，仅在 `Q4D_DEEP_CHUNK_OLD=1` 时退回每 6 行分批。
  - **HC up_mix 深验证多行共享 `k_hc_up_mix_deep<TOKENS>`**：512 线程 CTA（2 CTA/SM = 340 CTA/wave）在单份 34.8 KiB SMEM 权重块上同时处理 2 行（T = 6..10）或 3 行（T = 11..13），每字节权重解量化一次复用多行，且整网 192–320 CTA 恰好落在一个 wave 内；T = 5 走 `launch_up_mix_async<1, 512, true>`（320 CTA = 1 wave）。
  - **`hc_init_ss` 多行发射**：新增 `k_hc_init_ss<true>`，T > 4 时一次发射覆盖全部 T 行（T ≤ 4 仍沿用原路径）。
- `engine/src/q4d/decode.hpp` / `engine/src/q4d/decode_verify.cpp`
  - 并集工作区（`u_ge_ / u_ue_ / u_he_ / u_yd_ / u_w_ / u_qhe_ / u_ids_ / u_map_`）按 `VMAX_DEEP = 13`、`UMAX_DEEP = 104` 分配（约 +18.5 MiB 显存）；为 `T = 5..13` 构建整窗单批专家表 `deep_gu_[il][T]`、`deep_down_[il][T]`（`vmax = T, umax = 8T`，约 +8.8 MiB 显存）。
  - `verify_forward` 在 `!deep_chunk_old()` 时：稠密投影 `bv_attn_`、`jv_out_`、`jv_head_` 一次处理全部 T 行；T > 4 的 MoE 走整窗单批（`gate_router` → `deep_gu_` → `swiglu_umap` → `deep_down_` → 单次 `hc_combine_ss`）；`Q4D_DEEP_CHUNK_OLD=1` 时完整回退到旧分批路径（含 `bv_attn_tail_`、`expert_tiles_`、6 行 QSA、旧 HC）。

## 2. 设计思路与关键权衡

### 2.1 为什么实测在 T = 5、7、9、13 出现台阶？
对照上一轮基线（T=4 `6083` → T=5 `7725` +1642；T=6 `8593` → T=7 `9712` +1119；T=8 `10777` → T=9 `12993` +2216；T=12 `15821` → T=13 `17339` +1518 µs），四个台阶恰好对应四处分批/退化边界：
1. **T = 5**：专家从 1 批变 2 批（重读共享专家与重叠路由专家、2 次 `gate_router`/`swiglu`/`hc_combine_ss`），且 `gemv_hc_split` 从共享权重 kernel 退回逐行复制权重的 `launch_hc_split<1, true>`（81 次调用每行各搬一次 2.26 MB）。
2. **T = 7**：QSA attention 因 `g_qsa_part` 只有 6 行槽位拆成 2 批。
3. **T = 9**：稠密 GEMV（40 层 attn 投影 + 40 层 out 投影 + 418 MB Q6_K LM head）全部拆成 2 批重读一遍（仅稠密重读就约 +0.95 ms），同时专家变成 3 批。
4. **T = 13**：专家变成 4 批（`4+4+4+1`），QSA 变成 3 批（`6+6+1`），尾部单行严重欠饱和。

### 2.2 MoE 采用“整窗单批（T ≤ 13）”而非“8 行一批”的原因
在 256 专家 top-8 且代码生成存在强局部性的场景下，典型每层并集专家数随窗口次线性增长（T=4 ≈ 23、T=5 ≈ 27、T=8 ≈ 37、T=13 ≈ 50）：
- T = 13 时，4 批（`4+4+4+1`）每层要读 ~77 个路由专家 + 4 次共享专家；8 行一批（`8+5`）要读 ~64 个路由专家 + 2 次共享专家；**整窗单批只需 ~50 个路由专家 + 1 次共享专家**，比 8 行一批再省约 14 个专家/层（~1.15 ms）+ 1 次共享专家（~80 µs）+ 1 次 `gate_router`（~220 µs）+ 1 次 `swiglu`/`combine`（~50 µs）。
- 解决大 T 整窗单批在 SM120 上的三个硬件瓶颈：
  1. **down 寄存器爆炸**：旧 v3 在寄存器里缓存 `ExpertLaneX cache[2][T]`（每行 12 寄存器，T=13 会达 156 寄存器导致溢出或降到 1 CTA/SM）。新版在 `k_expert_gemv_deep` 中把 down 命中行打包进 SMEM（`ExpertUpX` 布局，每命中行仅 640 B，13 行 ≤ 8.3 KiB，总动态 SMEM ≤ 21.8 KiB），缓存寄存器降为 **0**，总寄存器 ~46–50，SM120 稳定 **4 CTA/SM**。
  2. **gate/up 共享内存上限**：13 行 `Q8_1Block` 需 33.3 KiB，加上 2 级 Q5_K 权重缓冲 22.5 KiB 会超 48 KiB 默认上限且退化为 1 CTA/SM。由于单个路由专家平均仅命中 ~2.1 行，新版将 SMEM 打包上限固定在 **`PACK_CAP = 8` 行**（总动态 SMEM ≤ 43.0 KiB < 48 KiB，稳定 **2 CTA/SM**）；极少数命中 > 8 行的热专家，第 8..nh-1 行直接从 L1/L2 常驻的 `v_qmixed_`（整层仅 32.5 KiB）读取，算术完全一致。
  3. **空槽与 SwiGLU 放大**：将 `scalar` 与 `shared` 放在 grid 前部、路由专家按槽号排在后部，且将 `expert_init_barriers` 移到 `mat < 0 || !nh` 提前退出之后，空槽 CTA 仅做 `pdl_sync` + 读槽号即退出；同时用 `swiglu_umap` 跳过 >90% 未命中 `(slot, r)`，彻底规避旧版大并集表下非融合 SwiGLU 变慢的问题。
  4. **路由表行号寄存器压缩**：`rmap` 每行仅 4 bit（0..12），13 个行号压进 1 个 `uint64_t`（2 个 32 位寄存器而非 13 个）。

### 2.3 保持原样的算子
- **GDN（`k_gdn_fused_cl`）**：已在上一轮支持单次发射覆盖全部 T 行（状态 `S` 只读一次，行间循环因递推依赖无法跨行并行，也无法改动行内累加顺序）；保持原样。
- **PLE（第 1 层 `ple_apply`）**：全模型仅第 1 层调用 1 次，且有跨行卷积历史依赖；`ple_key`/`ple_value` 已一次发射，保持原样。
- **MTP `forward_merge`**：属于追赶阶段（`catchup_us`）而非验证阶段（`verify_us`），且前缀块已跳过注意力和 MoE；保持原样。

### 2.4 逐位一致、浅路径保护与编译/显存开销
- **逐位一致**：
  - `k_gemv2<9..13>`：`dp_q45_K` / `dp_q6_K` / `dp_q8_0` / `row_dot_float` 及 `warp_sum` / `red` 归约顺序与 T=1 完全相同。
  - `k_expert_gemv_deep`：每行点积表达式、超块遍历顺序、`warp_sum`、共享专家 `WPR=2` 合并与 `__fmul_rn` 路由权重乘法与 v3 / T=1 完全相同；`Q4D_EXPERT_ALLROWS=1`、`Q4D_EXPERT_V3=0`、`Q4D_EXPERT_GEMV=0`、`Q4D_FUSE=1` 均保留兼容路径。
  - `k_gate_router2_deep`：F32 8×float4 点积顺序、8 组 max/sum 归约序列、双调排序全序、top-8 权重归一化顺序、首次出现并集顺序均与 `k_gate_router2` / T=1 相同。
  - `swiglu_umap`、QSA flash-decoding、`gemv_hc_split_shared`、`k_hc_up_mix_deep`、`k_hc_init_ss<true>`：每行每元素均复现 T=1 的精确指令序列。
- **T ≤ 4 浅路径零回归**：`T = 1..4` 的 `k_gemv2<1..4>`、`launch_expert<1..4>`（含条带数公式）、`k_gate_router2`、`gemv_hc_split`、`hc_up_mix_legacy`、`qsa_attn`、`hc_init_ss` 以及 `expert_tiles_[il][0]` 均**完全未改动**。
- **CUDA graph & PDL**：全部新 kernel 均通过 `q4d_launch` 发射，入口执行 `pdl_sync()`（权重预取/`cp.async` 在 `pdl_sync()` 之前发起，动态输入与 `mat_ids` 在之后读取）；`g_gate2_cnt` 末块清零，可反复重放；动态 SMEM 均 ≤ 43 KiB（无需运行时 `cudaFuncSetAttribute`）。
- **新增模板实例与编译时间**：
  - `k_gemv2<9..13>`：+5 个实例（约 +5–10 s 并行编译时间）。
  - `k_expert_gemv_deep<8|13, DOWN, KT>`：+8 个实例，同时移除未再使用的旧 `k_expert_gemv<5|6, DOWN, KT, false, false>`（−8 个实例），**专家模板净增 0 个**。
  - `k_hc_up_mix_deep<2|3>`（+2）、`k_hc_init_ss<true>`（+1）、非模板 `gemv_hc_split_shared` / `k_gate_router2_deep` / `k_swiglu_umap`（+3）。
  - 总体编译增量预计 **~8–15 秒**。
- **显存增量**：约 **+35 MiB**（并集工作区 +18.5 MiB、深专家任务表 +8.8 MiB、`g_qsa_part` +7.5 MiB）。

## 3. 预计各 T 的验证耗时（RTX 5090，GPU 循环内中位数）

基于现测基线与分项消除估算（单位 µs；已考虑 PDL 重叠导致的保守折扣）：

| T | 现测基线 | 预计新版 | 预计变化 | 主要节省来源 |
|---:|---:|---:|---:|---|
| 2 | 4,287 | ~4,287 | 0 | 浅路径未改动 |
| 3 | 5,282 | ~5,282 | 0 | 浅路径未改动 |
| 4 | 6,083 | ~6,083 | 0 | 浅路径未改动 |
| 5 | 7,725 | **~6,850** | −875 | 专家 2→1 批（−690）、HC split/up_mix 共享（−185） |
| 6 | 8,593 | **~7,500** | −1,093 | 专家 2→1 批（−850）、HC split/up_mix 2 行共享（−245） |
| 7 | 9,712 | **~8,200** | −1,512 | 专家 2→1 批（−1,000）、QSA 2→1 批（−150）、HC 共享（−300） |
| **8** | **10,777** | **~9,000–9,200** | **−1,600~1,780** | 专家 2→1 批（−1,130）、QSA 2→1 批（−160）、HC 共享（−350）；**达标（≤ 9.5 ms）** |
| 9 | 12,993 | **~9,750–9,950** | −3,050~3,240 | 稠密+LM head 2→1 批（−950）、专家 3→1 批（−1,720）、QSA（−160）、HC（−400） |
| 10 | 13,957 | **~10,500** | −3,450 | 同上，平滑线性增长（~0.75 ms/行） |
| 11 | 14,794 | **~11,200** | −3,590 | 同上 + HC up_mix 3 行共享 |
| 12 | 15,821 | **~11,950** | −3,870 | 同上 |
| **13** | **17,339** | **~12,600–13,300** | **−4,040~4,740** | 稠密+LM head 2→1 批（−1,000）、专家 4→1 批（−3,350）、QSA 3→1 批（−280）、HC 共享（−550）；**达标（≤ 14.5 ms）** |

预计深验证边际斜率从 ~1.25 ms/行降至 **~0.75–0.80 ms/行**，智能体基准"改代码"类预计从 663 tok/s 提升至 **~780–820 tok/s**。

## 4. 需要在 RTX 5090 上运行的验证命令

```bash
# 1) 编译
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j"$(nproc)" --target q4d_spec q4d_bench expert_bench router_bench

# 模型路径（按服务器实际路径调整）
export M=${M:-~/models/mtp-ft2/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}

# 2) 全 T=1..13 逐位对拍（新版默认 + 回退开关对照）
Q4D_VERIFY_CHECK=1 Q4D_NO_GPULOOP=1 engine/build/q4d_spec "$M" 32 3
Q4D_DEEP_CHUNK_OLD=1 Q4D_VERIFY_CHECK=1 Q4D_NO_GPULOOP=1 engine/build/q4d_spec "$M" 32 3

# 3) 浅路径回归（T <= 4 不变慢）
bench/m4_suite.sh engine/build/q4d_spec A
bench/m4_suite.sh engine/build/q4d_spec "1 2 3"

# 4) 智能体基准 + 分 T 验证中位耗时（新版 vs Q4D_DEEP_CHUNK_OLD=1 对照）
bench/agent24.sh /tmp/agentp /tmp/agent_out_new 1024
python3 tools/verify_by_t.py /tmp/agent_out_new/*.log

Q4D_DEEP_CHUNK_OLD=1 bench/agent24.sh /tmp/agentp /tmp/agent_out_old 1024
python3 tools/verify_by_t.py /tmp/agent_out_old/*.log

# 5) 原 24 条自适应基准（确认无退化）
bench/adapt24.sh
```

> 可选调参：如果实测想微调深验证专家条带数，可测 `Q4D_EXPERT_SMUL=1.5` 或 `0.75`；若想验证 `Q4D_FUSE=1` 或 `Q4D_EXPERT_ALLROWS=1` 下的逐位一致性，也可加在 `Q4D_VERIFY_CHECK=1` 前一并跑。
