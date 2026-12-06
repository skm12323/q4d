# 任务：GDN 融合 kernel 拆分到更多 SM（M4 P2a 补差距）

只写代码，不要连服务器（这里没有 GPU；编译、对拍、计时由我在 RTX 5090 上做）。在你的 worktree 里完成，回复里列出改动、设计、预期时间、我要跑的命令。

## 先读
- `engine/src/q4d/kernels.cu`：`k_gdn_fused<MultiRow>` 及其辅助函数（`gdn_load_history`、`gdn_conv_step`、`gdn_store_history`、`gdn_decay`、`quant_warp_q8_1`）、启动函数 `gdn_fused`
- `engine/src/q4d/launch.cuh`：`q4d_launch`，带 PDL 属性
- 调用处：`decode.cpp`（T=1）和 `decode_verify.cpp::verify_forward`（T 行）
- `docs/M4-HEADROOM.md`

## 现状
- 网格只有 32 个 CTA（每个 value 头一个），每个 1024 线程。5090 有 170 个 SM，大部分空着。
- 30 层合计：T=1 208 µs，T=2 335 µs，T=3 460 µs（无 PDL 的 nsys）。每多一行约 +4.2 µs/层。
- 每行要做的事：
  - 写状态快照，每层每行 2 MB（`srow[dst*...]`），5 槽环形缓冲；
  - 4 次 `__syncthreads`；
  - 一次 128 通道的 RMSNorm（`osum` 跨 4 个 warp）。

## 要求
1. **把一个头拆给多个 CTA**，例如每头 4 个，用 thread block cluster 和 DSMEM 交换跨 CTA 的归约分片：
   - 每个 CTA 负责该头 128 个输出通道 j 中的一段，状态 `S[h][j][*]` 的对应行留在寄存器里。
   - q/k（各 128 通道）的卷积和 L2 范数可以在每个 CTA 内各自重算，算术与原来相同。
   - 输出 RMSNorm 的 `ss = Σ_w osum[w]`（按 w=0..3 的顺序，每个 `osum[w]` 是 32 个通道的 `warp_sum`）需要从各 CTA 汇总，**汇总顺序和蝶形顺序必须与原 kernel 相同**。
   - q8_1 量化以 32 个通道为一组，组的划分不变。
2. **逐位相同**：S 快照、conv 历史快照、`o`、`on`、`qo` 都要与原 kernel 逐位一致。T=1 和多行两条路径都要。
3. **历史快照只能写一次**：conv 历史（q/k 只由头 h < GDN_HK 的一个 CTA 写，v 每个通道只写一次）不能被多个 CTA 重复写，也不能在别的 CTA 读之前被覆盖。
4. **兼容性**：
   - 保持 PDL（`pdl_sync()` 之前不能读上游数据）和 CUDA graph 捕获兼容。
   - cluster 启动需要在 `cudaLaunchKernelEx` 里同时设置 cluster 维度和 PDL 属性，为此写一个启动辅助函数。
   - 原 kernel 保留，用环境变量切换（例如 `Q4D_GDN_CLUSTER=0` 回到原版），新版默认开。
5. **可选**：每头拆 2、4、8 个 CTA 做成模板参数，用环境变量选择，方便我测。
6. **预期**：给出各 T 下预期的 µs。目标：T=1 ≤ 130 µs，T=3 ≤ 280 µs（30 层合计）。

## 验证（我来跑）
- `q4d_bench`：T=1 输出文本与改动前逐字节相同
- `bench/m4_suite.sh`：每组都要 SPEC == GREEDY、GPU == GREEDY
- `bench/nsys_verify.sh 2 /tmp/x gdn`：查看分项耗时
