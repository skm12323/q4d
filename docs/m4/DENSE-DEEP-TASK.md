# 任务：深验证（T=5..13）稠密投影激活复用 + 深路由降延迟（逐位一致）

只写代码，不要连服务器（这里没有 GPU；编译、对拍、计时由我在 RTX 5090 上做）。在你的 worktree 里完成，回复里列出改动、设计、预期收益、我要跑的命令。

## 背景
- 引擎：Qwen4-35B-A3B（40 层：30 个 GDN 层 + 10 个 QSA 层，N_EMBD=2048）单路投机解码，验证一次前向 T 行（T ≤ 13）。T ≥ 5 走深验证路径（`decode_verify.cpp` 的 `verify_forward`）。
- 每层的稠密投影（与 T=1 共用 `k_gemv2<T>`，`gemv.cu` 约 770–930 行）：
  - GDN 层：`bv_attn_` 批 = `qkv_gate` + `beta_alpha`；输出投影 `ssm_out`（`verify_dense`）。
  - QSA 层：`bv_attn_` 批 = `attn_q`/`attn_k`/`attn_v`/`idx_k`/`idx_q`；输出投影 `attn_out`。
  - 权重格式随张量不同（UD-Q4_K_XL：Q4_K / Q5_K / Q6_K / Q8_0 混合；请看 `model.cpp` 的 `WType` 与 `dp_q45_K` / `dp_q6_K` / `dp_q8_0`），输入激活是 q8_1（`j.qx`，每 token `in/32` 个 `Q8_1Block`）。
- `k_gemv2<T>`：每个 warp（或 wpr 个 warp）算**一行**，对 T 个 token 各做一遍点积，即每个权重 block 读一次、但 **T 个激活 block 每行都从 L1 / 全局重读一次**；行内 lane 划分、超块次序、`__fmaf_rn` 次序固定，T 行的 `warp_sum` 已在 12-12 改成转置多行归约（`gemv.cuh` 的 `warp_sum_multirow`，每行的加法树与 `warp_sum` 相同）。`__launch_bounds__(256, T <= 8 ? 8 : 3)`（T ≥ 9 用 3 是 12-12 刚改的：4 时寄存器上限 64 会溢出）。
- 先例：深验证 LM 头 `k_head_q6k<T, R>`（`gemv.cu` 搜 "Deep verify LM head"）对 Q6_K 每个 warp 处理 R 行，**每次激活加载给 R 行复用**，且每行的计算与 `dp_q6_K` + `warp_sum` 逐位相同，T=13 时明显快于 `k_gemv2`。
- 深路由 `k_gate_router3_deep`（`kernels.cu` 约 2750 行起）：网格 (32, ⌈T/4⌉) × 512 线程算门控 logits（F32 权重 256 × 2048 = 2 MB/层），最后一个完成的 CTA 做 T 行 softmax + top-8（每行一个 warp 的双调排序 + 秩选择）+ 并集 + 任务表。

## 实测（nsys 无 PDL，固定窗口 `Q4D_VERIFY_BENCH`，代码类提示，40 层合计，µs）

| T | 验证 kernel 合计 | 专家 | 稠密 `k_gemv2` | HC split + up_mix | 深路由 | GDN | LM 头 |
|---|---|---|---|---|---|---|---|
| 1 | ~3360 | 765 | 1459 | ~1100 | 281（浅路由） | 167 | — |
| ~5 | 5576 | 1580 | 1383 | 1240 | 405 | 190 | 280 |
| ~8 | 6941 | 2094 | 1584 | 1585 | 474 | 235 | 396 |
| ~12 | 8669 | 2587 | 2163 | 2009 | 585 | 316 | 342 |

- 稠密权重字节与 T 无关，T=1 时 1459 µs 基本是带宽 + 延迟；T≈12 时 2163 µs，多出的约 0.7 ms 来自每行重读 T 个激活和点积指令。
- 深路由每层 10–15 µs，而 2 MB F32 权重按带宽只要约 1.2 µs；单 CTA 尾部（T 行 top-8 + 并集 + 任务表）是串行延迟。

## 要做的
在保持逐位一致的前提下：
1. **（主要）稠密投影激活复用**：给 T ≥ 5 的稠密 `k_gemv2` 路径（`bv_attn_` 批和 `verify_dense` 的输出投影，各种权重格式）做 R 行一组的版本，每次激活加载给 R 行复用（参考 `k_head_q6k`），目标 T≈12 稠密合计 ≤ 1650 µs（现 2163），T≈8 ≤ 1350（现 1584），T≈5 不变慢。T ≤ 4 路径不许变慢（最好不动）。注意寄存器：R × T 个累加器 + R 行的解码值，T=13 时要防溢出（可按 T 选 R，或把 T 分成两段各跑一遍——但每个输出的累加次序必须与原来一样）。可以只为实际出现的 (格式, in) 组合写实例，其余回退 `k_gemv2`。
2. **（次要）深路由尾部降延迟**：目标 T≈12 每层 ≤ 9 µs（现约 15）。方向自定，例如 top-8 用更短的依赖链（每行 8 个值的 warp 级选择而不是 64 元素秩排序）、多 warp 并行处理各行、并集 / 任务表用 warp 级前缀和、把 logits 的 F32 GEMV 分到更多 CTA 让尾部 CTA 更早开始等。**top-8 的结果（含同值时按专家编号的次序 `gr_better`）、归一化权重、并集槽号与顺序、umap、任务表内容必须与现在完全一样**（任务表的条目顺序可以不同，只影响调度）。
3. 先给出耗时估算依据（字节、指令数、依赖链长度），再决定改哪里。

## 约束
- **逐位一致**：每个输出元素的计算（q8_1 激活、每 lane 部分和划分、超块遍历次序、`__fmaf_rn` / 乘加次序、归约树）必须与现在的 `k_gemv2<T>` 完全相同（`warp_sum_multirow` 与 `warp_sum` 等价，可以用）。`Q4D_VERIFY_CHECK=1`（T=1..13 logits / 隐藏状态 / 所有前缀提交逐位对拍）必须通过，端到端 GPU == GREEDY、SPEC == GREEDY。
- 可被 CUDA graph 捕获；PDL 照现有写法（权重可在 `pdl_sync()` 之前预取到 L2，激活 / 路由输入只能在之后读）；不新增 host 同步。
- 不要用 `.shared::cluster` 形式的 `cp.async.bulk`（会让驱动把设备栈抬到约 3.4 GB），不要设 `cudaLimitStackSize`。
- 用 `cuobjdump --dump-resource-usage` 能看到的寄存器 / 栈：新 kernel 不允许有明显溢出（STACK ≤ 8 B）。
- 保留开关回退：`Q4D_DENSE_DEEP=0` 回到现在的稠密路径，`Q4D_ROUTER_DEEP4=0` 回到现在的深路由。
- 说明新增模板实例、SMEM / 寄存器 / 网格尺寸。
- 主要改 `gemv.cu` / `gemv.hpp`、`kernels.cu`（路由）、`decode_verify.cpp`（调用处）。

## 验证（我来跑）
- `Q4D_VERIFY_CHECK=1 engine/build/q4d_spec $M 64 5 @/tmp/agentp/agent_{edit,quote,multi}_0.txt`
- `Q4D_VERIFY_BENCH=30`（T=1..13 固定窗口验证耗时）+ `bench/nsys_vbench.sh` / `bench/vbench_split.py`（nsys 按 T 分类）
- `bench/agent24.sh`、`bench/adapt24.sh`，全部 GPU == GREEDY
