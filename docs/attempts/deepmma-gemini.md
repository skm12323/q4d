# P4 深验证（T ≥ 5）稠密 GEMV 与专家 int8 Tensor Core（MMA）实现总结

本轮在独立 git worktree 内完成深验证（T = 5..13）稠密 GEMV（含 Q6_K LM head）与 MoE 专家（路由 Q4_K / Q5_K / Q6_K 与共享 Q8_0）的 int8 Tensor Core（`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`）改造，并将全部相关路径（T=1 解码、T=2..4 浅验证、T=5..13 深验证、MTP 层）统一为同一种“每块精确整数点积 + 一次浮点缩放 + 相同块归约顺序”的规范算术，确保 `Q4D_VERIFY_CHECK=1` 全窗口逐位一致，同时保留 `Q4D_MMA=0` 一键回退到原 DP4A 算术与实现。未连服务器、未在本机编译或运行。

---

## 1. 修改的文件

仅修改工作区内以下 3 个源码文件（所有调用方 `decode.cpp` / `decode_verify.cpp` / `mtp.cpp` / `expert_bench.cpp` / `gemv2_bench.cu` 均通过 `gemv2` / `gemv2_batch` / `gemv2_expert_batch` / `make_expert_gemv_plan` 接入，无需改动外部调用代码）：

1. `engine/src/q4d/common.hpp`
   - 新增 `mma_enabled()`：读取环境变量 `Q4D_MMA`，默认开启（`true`），设为 `Q4D_MMA=0` 时完整回退到原 DP4A 算术与 kernel 实现。
   - 新增 `mma_expert_nh()`：读取环境变量 `Q4D_MMA_NH`，默认 `3`（合法范围裁剪到 `1..5`），控制深验证路由专家走 MMA 与轻量统一 DP4A 的命中行数阈值。

2. `engine/src/q4d/gemv.hpp`
   - 在 `ExpertGemvPlan` 中新增 `bool blk_dot = false`（是否在建 plan 时启用统一整块精确整数点积 + 深验证 MMA）与 `int mma_nh = 3`（深验证路由专家 MMA 命中行数阈值）。

3. `engine/src/q4d/gemv.cu`
   - **公共基础与统一整块点积算术（DP4A 侧）**：
     - 新增 `load_word_opt`、`warp_sum_g8`、`warp_sum_g4`、`mma_m16n8k32_s8`、`decode_k45_hdr`、`k45_pair_term`、`q6k_pair_term`、`sub32_u8x4`。
     - 新增 `dp_q8_0_blk<T, HCNORM>`（8 lane/块，3 步整数 `shfl_xor` 规约后由 `sub==0` 做一次 `__fmaf_rn(__fmul_rn(dw, dx), (float)q, sum)`，再 `warp_sum_g4`）。
     - 新增 `dp_q45_K_1lane<T, Q5>`（`in=2048, wpr=1` 专用，**0 次整数 shuffle**，每 lane 独立算 1 个 64 元素子块对）、`dp_q45_K_4lane<T, Q5>`（`in=512, wpr=1` 专用，仅 2 次整数 shuffle + `warp_sum_g8`）、`dp_q45_K_blk<T, Q5>`（自动分派 1lane / 4lane / 通用 8-lane）。
     - 新增 `dp_q6_K_1lane<T>`（`in=2048, wpr=1` LM head 专用，**0 次整数 shuffle**）、`dp_q6_K_4lane<T>`（`in=512, wpr=1` down 专用，仅 2 次整数 shuffle + `warp_sum_g8`）、`dp_q6_K_blk<T>`。
     - 新增浅验证专家 v3 统一算术结构与函数：`ExpertPairX`、`expert_pack_up_blk`、`ExpertDownBlkX`（down 激活缓存从 12 寄存器/行降至 **8 寄存器/行**）、`expert_cache_down_blk`、`dp_expert_v3_blk`、`ExpertDownCache<T, BLK_DOT>`。
   - **浅路径与回退 kernel 更新**：
     - `k_gemv2` 拆分为浅路径编译期特化 `k_gemv2<1..4, BLK_DOT>`（`BLK_DOT` 为编译期常量，无运行时分支）与深路径回退 `k_gemv2_deep<5..13>`（运行时 `bool blk_dot`，用于 `Q4D_MMA=0` 或非 MMA 形状回退）。
     - `expert_stripe` 与 `k_expert_gemv` 新增编译期模板参数 `bool BLK_DOT = false`：通过 `ExpertDownCache<T, BLK_DOT>` 避免 `union` 导致的局部内存溢出，T=1..4 热循环内零运行时分支，且 `Q4D_MMA=0` 时走 100% 未改动的原版代码。
   - **深验证稠密 MMA kernel（T = 5..13，分桶 `N_TILES = 1` 对应 T=5..8、`N_TILES = 2` 对应 T=9..13）**：
     - `mma_q8_0_2048<N_TILES>`（16 行/CTA，8 warp = 8 条流）、`mma_q8_0_4096<N_TILES>`（8 行/CTA，保证 `out=2048` 时 256 CTA 满载 170 SM）、`mma_q8_0_512<N_TILES>`（32 行/CTA）。
     - `q6k_mma_sb_glob<N_TILES>` + `mma_q6_k_2048<N_TILES>`：**块对角 `m16n8k32` 加速 Q6_K LM head**（16 行/CTA，单条 MMA 指令拆开两个 16 元素子块，零 shuffle 合并整数尺度）。
     - 入口 kernel：`k_gemv2_mma_q8_4096<1|2>`、`k_gemv2_mma_q6k<1|2>`、`k_gemv2_mma_batch<1|2>`（每 CTA 合并 4 个原 `gemv2` 块，支持混合批量如 QSA 的 `Q8_0 + BF16`，未覆盖格式内联走 `gemv2_fallback_float` 或 `__noinline__` 走 `gemv2_fallback_quant`）。
   - **深验证专家 MMA kernel（T = 5..13，`N_TILES ∈ {1, 2}`）**：
     - `k_expert_gemv_deep_mma<N_TILES, DOWN, KT>` + `expert_stripe_deep_mma` + `q45k_mma_sb` + `q6k_mma_sb_smem` + `expert_load_down_x_smem` + `expert_copy_tile`。
     - 共享专家（Q8_0 `gate_sh`/`up_sh`/`down_sh`）全走 MMA；路由专家（Q4_K / Q5_K / Q6_K）在 `nh >= p.mma_nh` 时走 MMA，在 `nh < p.mma_nh`（1..4 行冷专家）时走轻量统一 DP4A（`MAX_DP_NH = 4`，无 SMEM 激活重排开销）。
     - 权重 SMEM 采用奇 16B 步长零 bank conflict 填充（`RB_PAD`：Q4_K 1168 B、Q5_K 1424/368 B、Q8_0 2192/560 B；down Q6_K 保持 420 B 整块 TMA）；down 激活 SMEM 每行填充为 `DOWN_X_TOK_BYTES = 656 B`（`(656/4)%32 == 4`）消除 8-way bank conflict 并支持融合 SwiGLU。
   - **调度更新**：更新 `make_expert_gemv_plan`、`launch_gemv2`、`launch_expert`、`launch_expert_deep_mma`、`gemv2_expert_batch`、`gemv2`、`gemv2_batch`。

---

## 2. 设计思路与关键技术点

### 2.1 统一规范算术（如何保证 T=1、浅验证、深验证、MTP 100% 逐位一致）

所有量化 GEMV（无论走 T=1 DP4A、T=2..4 浅专家 v3/pipe、T=5..13 稠密 MMA、还是深专家混合 MMA/DP4A）严格遵循同一套块级整数点积 + 浮点归约树定义，且显式使用 `__fmul_rn` / `__fmaf_rn` 防止编译器 FMA 收缩差异：

| 权重格式 | 块内精确整数点积与单次缩放 | 块间浮点归约树（全路径一致） |
|---|---|---|
| **Q8_0** | 32 元素整数点积 `q = Σ w_i x_i`，`__fmaf_rn(__fmul_rn(dw, dx), (float)q, acc)` | 固定 `4*W` 条独立流（`W = gemv2_wpr`，`in=512/2048/4096` 对应 `W=1/2/4`），每条流顺序累加 `b = k, k+4W, ...` 得 `S[k]`；每组 `P[p] = (S[4p+0]+S[4p+2]) + (S[4p+1]+S[4p+3])`，组间顺序 `(((P[0]+P[1])+...)+P[W-1])`。 |
| **Q4_K / Q5_K** | 子块对 `(2g, 2g+1)` 各自求精确 32 元素整数点积 `q0, q1`，不再乘 `0.125f` 分摊 `dmin`，直接做 `k45_pair_term(d, dmin, s0, s1, m0, m1, q0, q1, a0.d, a1.d, a0.s, a1.s)` | **`in=2048, wpr=1`（gate/up）**：平衡二叉树 `S[g] = ((t0+t4)+(t2+t6)) + ((t1+t5)+(t3+t7))`，再 `(S[0]+S[2]) + (S[1]+S[3])`。<br>**`in=512, wpr=1`（down）**：`S[g] = t(0,g)+t(1,g)`，再 `(S[0]+S[2]) + (S[1]+S[3])`。<br>**其他形状（如 MTP `eh_proj` `in=4096, wpr=2`）**：通用 8-lane 整数归约 + `warp_sum_g4` + 跨 warp 求和。 |
| **Q6_K** | 每 32 元素块内两个 16 元素子块分别求精确整数点积 `p, q`，合并 `i = sc_lo*p + sc_hi*q`（最大绝对值 `≤ 16.6M`，离 `int32` 上限有 128× 余量），再做 `q6k_pair_term(d, i0, i1, a0.d, a2.d)` | **`in=2048, wpr=1`（LM head）**：与 Q4_K/Q5_K gate/up 完全相同的平衡二叉树（精确对应 `1-lane-per-pair` + `warp_sum`）。<br>**`in=512, wpr=1`（down Q6_K）**：`S[grp] = t(0,grp)+t(1,grp)`，再 `(S[0]+S[2]) + (S[1]+S[3])`。 |

### 2.2 Q6_K LM head 与 Q6_K down 的块对角 `m16n8k32` 技巧

Q6_K 的难点在于每个 32 元素组包含两个独立的 16 元素有符号尺度（`sc_lo` 管 `k=0..15`，`sc_hi` 管 `k=16..31`），普通 `m16n8k32` 会把 `k=0..31` 混加在一起。

我们构造 **块对角 `16×32` 矩阵 A**：
$$
A = \begin{pmatrix} W_{\text{lo}}[8 \times 16] & 0_{8 \times 16} \\ 0_{8 \times 16} & W_{\text{hi}}[8 \times 16] \end{pmatrix}
$$
即每个 lane 只填 `a0 = w_lo`、`a1 = 0`、`a2 = 0`、`a3 = w_hi`，执行**单条** `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`：
- 累加器输出 `d0, d1` 是行 `gid`（`0..7`）在 `k = 0..15` 上的精确整数点积 `p`；
- 累加器输出 `d2, d3` 是**同一行 `gid`** 在 `k = 16..31` 上的精确整数点积 `q`，并且**落在同一个线程内**！
- 无需任何 warp shuffle，线程本地直接计算 `i = sc_lo * p + sc_hi * q`。

由此，**417 MB 的 Q6_K LM head（`248320 × 2048`）与 Q6_K down 专家均可直接用原生 int8 Tensor Core 加速**。按有效算力折半估算（~419 TOPS），LM head 在 T=13 时计算耗时仅 ~31 µs，完全隐藏在 ~278 µs 的 DRAM 搬运之后（DP4A 在 T=13 时计算受限需 ~750–900 µs），单 LM head 即可省 ~450–600 µs。

### 2.3 浅路径（T ≤ 4）性能保护（为何几乎无额外开销）

任务书第 4 条要求尽量压低统一算术给 T=1 / 浅路径带来的开销：
1. **`in=2048` 的 K-quant（路由 gate/up Q4_K/Q5_K 与 LM head Q6_K）—— 零整数 shuffle**：
   - 原本每 warp 有 32 个 lane 按 `4 × 8` 协作算 1 个超块再循环 8 个超块；改为 `b = lane >> 2`（8 个超块）、`g = lane & 3`（4 个子块对），**每个 lane 独占 1 个 64 元素子块对**，在寄存器里用 16 次 `__dp4a` 算完完整整数点积，做 1 次 `k45_pair_term`/`q6k_pair_term` 后直接做原版同样的 5 步 `warp_sum`。
   - **不仅多了 0 次 shuffle**，还把浮点 `k45_pair_term` 和 header 解码次数减少到原来的 **1/8**（每个子块只解一次 header、做一次缩放）。
2. **`in=512` 的 K-quant（路由 down Q5_K/Q6_K）—— 仅 2 次整数 shuffle + 缓存寄存器减 1/3**：
   - `b = lane >> 4`（2 超块）、`g = (lane >> 2) & 3`（4 对）、`sub = lane & 3`（4 lane 协作 1 对，每 lane 2 次 `__dp4a`）。
   - 仅需 `o = 2, 1` 两步整数 `shfl_xor`，末段改为 3 步 `warp_sum_g8`（总 shuffle 数相比原版 `warp_sum` 5 步保持 **2 + 3 = 5 步持平**！），同时 v3 寄存器缓存 `ExpertDownBlkX` 从 `12` 降到 `8` 寄存器/行（T=4 省 16 寄存器/线程）。
3. **Q8_0（稠密投影与共享专家）**：
   - 8 lane/块需要 3 步整数 `shfl_xor` + 2 步 `warp_sum_g4`（总 5 步 shuffle，但对 T 个 token 交错发射隐藏延迟，且末段仅 2 步浮点 shuffle）；T ≤ 4 时 Q8_0 高度受限于 DRAM 带宽（LM/GDN/QSA 1.19–1.26 TB/s），3 步每 32B 块的整数 shuffle 可被内存延迟掩盖，预计对 T=1..4 影响在 **≤ 0.5%（~0–40 µs）**。
4. **编译期分离**：`k_gemv2<1..4, BLK_DOT>` 与 `k_expert_gemv<..., BLK_DOT>` 全部编译期特化，浅路径热循环内无运行时分支，也无 `union` 寄存器溢出风险。

### 2.4 深验证专家混合架构（`k_expert_gemv_deep_mma`）

在深验证（T = 5..13）下，活跃并集专家中相当一部分只命中 `1..2` 行（冷专家，内存搬运受限），另一部分热专家（`nh ≥ 3`）及全部共享专家（`nh = T`）承载了大部分计算量：
- **共享专家（Q8_0）**：必然命中全部 `T` 行，始终走 MMA（`gate_sh`/`up_sh` `TILE=8`，`down_sh` `TILE=16`）。
- **路由专家 `nh >= mma_nh`（默认 `3`）**：走 MMA（`gate/up` `TILE=16`，`down Q5_K/Q6_K` 均为 `TILE=16`）。`gate/up` 激活 `v_qmixed_` 整层仅 `13 × 2.5 KiB = 32.5 KiB` 常驻 L1，MMA 线程直接读 `j.qx`（无需 SMEM 打包，节省 >20 KiB SMEM）；`down` 激活搬入/融合量化到 656 B/行零冲突 SMEM。
- **路由专家 `nh < mma_nh`（`1..2` 行，最多 `4` 行）**：直接走轻量统一 DP4A（`MAX_DP_NH = 4`，仅占 4 个 float 累加器寄存器；`gate/up` 走 0-shuffle `dp_q45_K_1lane`，`down` 走 2-shuffle `dp_q45_K_4lane`/`dp_q6_K_4lane`），避免冷专家做空 8 列 MMA 的 padding 浪费。
- **复用 2 KiB 静态归约缓冲 `red[512]`**：所有 5 种 MMA 分支分半行/分 `N_TILES` 复用同一块 2 KiB 静态 SMEM，使全部分支总 SMEM 均严格 `< 48 KiB`，**无需运行时 `cudaFuncSetAttribute`**。

### 2.5 资源占用（寄存器 / SMEM / SM120 驻留 / 模板实例数）

RTX 5090（SM 120）单 SM 资源：65,536 个 32 位寄存器、100 KiB 共享内存。

| Kernel | 线程数 | 静态 SMEM | 动态 SMEM（T=8 / T=13） | 总 SMEM（T=13） | 预计寄存器/线程 | `__launch_bounds__` / SM120 驻留 |
|---|---:|---:|---:|---:|---:|---|
| `k_gemv2_mma_q8_4096<1\|2>` | 256 | 4 / 8 KiB | 0 | 8.0 KiB | ~42 / ~52 | 4 CTA/SM（1024 线程/SM） |
| `k_gemv2_mma_q6k<1\|2>` | 256 | 2 / 4 KiB | 0 | 4.0 KiB | ~48 / ~58 | 4 CTA/SM（1024 线程/SM） |
| `k_gemv2_mma_batch<1\|2>` | 256 | 4.7 / 8.7 KiB | 0 | 8.7 KiB | ~48 / ~62 | 4 CTA/SM（1024 线程/SM） |
| `k_expert_gemv_deep_mma` `gate/up Q4_K` | 256 | 2.02 KiB | 36.5 / 36.5 KiB | **38.5 KiB** | ~52 / ~72 | 2 CTA/SM（77.0 ≤ 100 KiB） |
| `k_expert_gemv_deep_mma` `gate/up Q5_K` | 256 | 2.02 KiB | 44.5 / 44.5 KiB | **46.5 KiB** | ~56 / ~76 | 2 CTA/SM（93.0 ≤ 100 KiB） |
| `k_expert_gemv_deep_mma` `down Q5_K` | 256 | 2.02 KiB | 22.6 / 25.8 KiB | **27.8 KiB** | ~50 / ~66 | **3 CTA/SM**（83.5 ≤ 100 KiB） |
| `k_expert_gemv_deep_mma` `down Q6_K` | 256 | 2.02 KiB | 22.6 / 25.8 KiB | **27.8 KiB** | ~50 / ~66 | **3 CTA/SM**（83.5 ≤ 100 KiB） |

> 注：所有 kernel 总 SMEM 均 `< 48 KiB`，CUDA 默认即可直接发射并捕获进 CUDA Graph；PDL 全部沿用 `q4d_launch` + `pdl_sync()`（稠密 MMA 在 `pdl_sync()` 前完成静态 L2 权重预取）。

**新增 `__global__` 模板实例数统计（净增 +38 个）**：
- `k_gemv2<1..4, true>`：**+4**（保留 `k_gemv2<1..4, false>` 原 4 个）
- `k_gemv2_deep<5..13>`：**0**（替换原 `k_gemv2<5..13>` 共 9 个，运行时选 `blk_dot`）
- 稠密 MMA：`k_gemv2_mma_q8_4096<1|2>`（+2）、`k_gemv2_mma_q6k<1|2>`（+2）、`k_gemv2_mma_batch<1|2>`（+2），小计 **+6**
- 浅验证专家统一算术 `k_expert_gemv<..., BLK_DOT=true>`：仅实例化实际启用组合（`T=1` 非流水 4 个、`T=2` 流水 4 个、`T=2..4` 非流水 v3 12 个），小计 **+20**（未动原 56 个 `BLK_DOT=false` 实例；若用户在 `Q4D_MMA=1` 下手动设置 `Q4D_EXPERT_V3=0`，T=2..4 自动走逐位一致的 `gemv2_batch`）
- 深验证专家 MMA `k_expert_gemv_deep_mma<1|2, DOWN, KT>`：**+8**（保留原 `k_expert_gemv_deep<8|13, DOWN, KT>` 供 `Q4D_MMA=0`）
- 合计净增 **+38** 个 `__global__` 实例（预计并行编译增量约 ~15–25 秒）。

---

## 3. 预计各 T 的验证耗时（RTX 5090，GPU 循环内中位数）

参照 P4 1c 实测基线与 nsys 分项（无 PDL 下 T=4 → T=13：稠密含 LM head `1,746 → 3,737 µs`，专家 `1,822 → 4,355 µs`），考虑 PDL 重叠与真实并集命中分布后的保守预计（单位 µs）：

| T | P4 1c 基线（`Q4D_MMA=0`） | 预计新版（`Q4D_MMA=1`） | 预计变化 | 主要来源 |
|---:|---:|---:|---:|---|
| 2 | 4,287 | ~4,290 | ~0 | 浅路径统一 DP4A（gate/up 与 LM head 0 shuffle，down 减寄存器） |
| 3 | 5,282 | ~5,290 | ~0 | 同上 |
| 4 | 6,083 | ~6,095 | +0~30 | 同上（Q8_0 3 步整数 shuffle 大致被 DRAM 掩盖） |
| 5 | 6,941 | **~6,500–6,700** | −250~440 | 稠密+LM head 切 MMA（−170~250）、共享+热专家 MMA（−80~190） |
| **8** | **9,248** | **~8,050–8,350** | **−900~1,200** | 稠密+LM head 回 DRAM 顶（−600~750）、专家 MMA（−300~450） |
| 9 | 10,278 | **~8,900–9,250** | −1,050~1,380 | `N_TILES=2` 稠密+LM head（−650~800）、专家 MMA（−400~580） |
| **13** | **15,142** | **~12,200–12,800** | **−2,350~2,950** | 稠密+LM head（−1,400~1,600，含 LM head ~500 µs）、专家 MMA（−900~1,350） |

- 深验证 T=4→13 边际斜率预计从 ~1.01 ms/行（T=11..13 约 1.28 ms/行）降至 **~0.68–0.75 ms/行**。
- 智能体基准"改代码"类预计从 749.4 tok/s 进一步提升至 **~820–860 tok/s**。
- 注：专家部分在 `T=5..13` 的实际收益取决于真实 prompt 下热专家（`nh ≥ 3`）的占比，可在实测后用 `Q4D_MMA_NH=2 / 3 / 4` 快速 A/B 验证最优阈值。

---

## 4. 需要在 RTX 5090 上运行的命令

```bash
# 1) 编译（含主程序与微基准）
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j"$(nproc)" --target q4d_spec q4d_bench expert_bench gemv2_bench

# 模型路径（按服务器实际路径调整）
export M=${M:-~/models/mtp-ft2/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}

# 2) 微基准逐位对拍与分 T 测速（新旧算术各跑）
engine/build/gemv2_bench
Q4D_MMA=0 engine/build/gemv2_bench
engine/build/expert_bench
Q4D_MMA=0 engine/build/expert_bench

# 3) 端到端全窗口 T=1..13 逐位对拍（新版默认 + Q4D_MMA=0 回退）
Q4D_VERIFY_CHECK=1 Q4D_NO_GPULOOP=1 engine/build/q4d_spec "$M" 32 3
Q4D_MMA=0 Q4D_VERIFY_CHECK=1 Q4D_NO_GPULOOP=1 engine/build/q4d_spec "$M" 32 3

# 可选：附加检验融合 SwiGLU / 全行专家 / 旧分批开关下的逐位一致
Q4D_FUSE=1 Q4D_VERIFY_CHECK=1 Q4D_NO_GPULOOP=1 engine/build/q4d_spec "$M" 32 3
Q4D_EXPERT_ALLROWS=1 Q4D_VERIFY_CHECK=1 Q4D_NO_GPULOOP=1 engine/build/q4d_spec "$M" 32 3

# 4) 浅路径（T <= 4）与原 24 条速度回归（对照 Q4D_MMA=0）
bench/m4_suite.sh engine/build/q4d_spec A
Q4D_MMA=0 bench/m4_suite.sh engine/build/q4d_spec A
bench/adapt24.sh
Q4D_MMA=0 bench/adapt24.sh

# 5) 智能体基准 + 分 T 验证中位耗时（新版 vs Q4D_MMA=0 对照）
bench/agent24.sh /tmp/agentp /tmp/agent_out_mma 1024
python3 tools/verify_by_t.py /tmp/agent_out_mma/*.log

Q4D_MMA=0 bench/agent24.sh /tmp/agentp /tmp/agent_out_dp4a 1024
python3 tools/verify_by_t.py /tmp/agent_out_dp4a/*.log

# 可选：扫 Q4D_MMA_NH=2 / 4 找深验证专家 MMA 最优命中行阈值
Q4D_MMA_NH=2 bench/agent24.sh /tmp/agentp /tmp/agent_out_nh2 1024
python3 tools/verify_by_t.py /tmp/agent_out_nh2/*.log
Q4D_MMA_NH=4 bench/agent24.sh /tmp/agentp /tmp/agent_out_nh4 1024
python3 tools/verify_by_t.py /tmp/agent_out_nh4/*.log

# 6) 质量检查：teacher forcing KL 扫描（新版 vs Q4D_MMA=0 对比 llama.cpp）
Q4D_KL_SWEEP=128 Q4D_LLAMA_REF=1 engine/build/q4d_spec "$M" 128 3 "@/tmp/longp/en_2k.txt"
Q4D_MMA=0 Q4D_KL_SWEEP=128 Q4D_LLAMA_REF=1 engine/build/q4d_spec "$M" 128 3 "@/tmp/longp/en_2k.txt"
```
