# 任务：深验证（T=5..13）HC split + up_mix 提速（逐位一致）

只写代码，不要连服务器（这里没有 GPU；编译、对拍、计时由我在 RTX 5090 上做）。在你的 worktree 里完成，回复里列出改动、设计、预期收益、我要跑的命令。

## 背景
- 引擎：Qwen4-35B-A3B 单路投机解码，验证一次前向 T 行（T ≤ 13）。每层两次 HC 混合（attn 前、ffn 前），共 80 次，入口 `decode_verify.cpp` 的 `Decoder::hc_mix_v`：
  1. `gemv_hc_split`（`gemv.cu` 约 240–420 行）：权重 `hc_*_down_inject`（Q8_0，260 行 × 8192 输入 = 4 路 × 2048，每行每路 `HC_ROUTE_BYTES` = 64 块 × 34 B），输入 `v_xw_`（FP32，每 token 8192 个），输出 `P[token][route][row]`。每个输出 = 偶数块链 `acc0` 与奇数块链 `acc1` 各自按 b 升序累加 `h2f(d) * q * x`，再 `warp_sum(acc0) + warp_sum(acc1)`。深验证现用 `gemv_hc_split_rows2<2>`（T=5..8，每 token 两个 warp 各算一条奇偶链，每 CTA 2 行）或 `gemv_hc_split_rows<2>`（T ≥ 9，每 token 一个 warp，每 CTA 2 行），网格 (130, 4)。
  2. `hc_up_mix`（`kernels.cu`，深验证 `k_hc_up_mix_deep<TOKENS>`，约 480–560 行，启动在约 2200 行）：先由 P 算 `lo = silu(...)`（256 个），再乘 `hc_up`（Q8_0，256 输入 × 8192 输出）得 gate，最后与 `xw` 混合写 `mixed`（并量化成 q8_1 给后续稠密投影）、`v`。网格 (64, ⌈T/TOKENS⌉)，TOKENS = 2 或 3，每个 CTA 把本 CTA 负责的 32 个输出维度 × 4 路的权重（34.8 KB）搬进 SMEM，只给 TOKENS 个 token 用；每个 warp 算 8 个输出 × TOKENS 个 token，每个都做一次 `warp_sum`。
- 已有的可复用工具：`gemv.cuh` 的 `warp_sum_multirow<N>` / `multirow_lane` / `multirow_index`（转置蝶形多值归约，每个值的加法树与 `warp_sum` 相同，N 个值只要约 N + 4 次 shuffle 而不是 5N 次）。

## 实测（nsys 无 PDL，固定窗口验证，代码类提示，每次调用平均 µs）

| T | HC split | up_mix | 两者 × 80 次合计 | 验证 kernel 合计 |
|---|---|---|---|---|
| ≈1 | ~3.5 | ~5 | ~1.1 ms | 3.4 ms |
| ≈6 | 6.6（rows2<2>，网格 130×4，320 线程） | 8.8（TOKENS 2，网格 64×3） | 1.24 ms | 5.2 ms |
| ≈11 | 12.4（rows<2>，网格 130×4，352 线程） | 11.2（TOKENS 3，网格 64×4） | 1.9 ms | 7.4 ms |

- 每次调用权重只有约 2.2–2.3 MB（按带宽约 1.3 µs），x / xw 每 token 32 KB。
- HC split：每个 CTA 只算 2 行，却要为每个 token 从 L2 重读 8 KB 的 x 片段 → T=12 时每次调用约 50 MB 的 L2 读；每个 warp 每行两次 `warp_sum`。
- up_mix：权重按 token 组重复搬（T=12 时 4 遍）；每个 warp 24 次 `warp_sum`（约 120 次 shuffle）对约 190 次 FMA。

## 要做的
在保持逐位一致的前提下，目标 T≈11 时 HC split ≤ 6 µs/次、up_mix ≤ 6 µs/次，T≈6 时两者合计 ≤ 9 µs；T ≤ 4 路径不许变慢（最好不动）。先给出估算依据（字节、L2 流量、依赖链、波次），再决定改哪里。方向自定，例如：
- HC split：每个 warp 把自己那条奇偶链要用的 x（32 块 × 每 lane 1 个 float）放在寄存器里，对 CTA 内多行权重（SMEM 分块流水）复用；每 CTA 行数增大以减少 x 重读；多行的 `warp_sum` 用转置多值归约。
- up_mix：每个 CTA 覆盖更多 token（权重只搬一遍），用转置多值归约降低 shuffle；或把 lo 的计算与 gate GEMV 重叠。
- 也可以考虑把 split 与 up_mix 合成一个 kernel（split 的输出 P 很小：T × 4 × 260），但要注意 up_mix 需要完整的 P（所有 260 行）。

## 约束
- **逐位一致**：每个输出（P、lo、gate、mixed、v、q8_1 量化结果）的计算必须与现在完全相同：同样的乘法表达式 `h2f(d) * q * x`（注意运算次序：`(h2f(d) * (float) q) * x`）、同样的奇偶链划分与 b 升序累加、同样的 `warp_sum` 加法树（`warp_sum_multirow` 等价，可用）、同样的 `acc0 + acc1` 合并、up_mix 里同样的 sc / lo / gate / m 的求和次序。`Q4D_VERIFY_CHECK=1` 必须通过，端到端 GPU == GREEDY。
- 可被 CUDA graph 捕获；PDL 照现有写法（权重可在 `pdl_sync()` 之前开始搬，激活只能在之后读）；不新增 host 同步。
- 不要用 `.shared::cluster` 形式的 `cp.async.bulk`，不要设 `cudaLimitStackSize`；新 kernel `cuobjdump --dump-resource-usage` 的 STACK ≤ 8 B。
- 保留开关回退：`Q4D_HC_DEEP2=0` 回到现在的两个 kernel。
- 说明新增模板实例、SMEM / 寄存器 / 网格尺寸。主要改 `gemv.cu`、`kernels.cu`、`decode_verify.cpp`。

## 验证（我来跑）
- `Q4D_VERIFY_CHECK=1 engine/build/q4d_spec $M 64 5 @/tmp/agentp/agent_{edit,quote,multi}_0.txt`
- `Q4D_VERIFY_BENCH=30` + `bench/nsys_vbench.sh` / `bench/vbench_split.py`
- `bench/agent24.sh`、`bench/adapt24.sh`，全部 GPU == GREEDY
