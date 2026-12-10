# 任务：降低深验证（T = 5..13）中 GDN 层的成本（P4）

只写代码，不要连服务器（这里没有 GPU；编译、对拍、计时由我在 RTX 5090 上做）。在你的 worktree 里完成，回复里列出改动、设计、预期收益、我要跑的命令。

## 背景
- 引擎：Qwen4-35B-A3B 单路解码，40 层里 30 层是 GDN（gated delta net，线性注意力），10 层是 QSA。深验证一次处理 T 行草稿（查找草稿最多 13 行，MTP 草稿最多 6 行），每行的输出必须与逐步解码（T=1）逐位一致。
- GDN 深窗走 `engine/src/q4d/kernels.cu` 的 `k_gdn_fused_cl`（cluster 版，模板 `MultiRow` / `NS` / `Slots`），入口 `gdn_fused(...)`，调用方 `engine/src/q4d/decode_verify.cpp` 的 `verify_forward`（`T > VMAX` 时用深环 `DEEP_SLOTS = 14`）。状态：每层 `d_S_[il]`（`slots × GDN_STATE_SIZE` FP32，32 个 value 头 × 128 × 128）与卷积历史 `d_cs_[il]`；每行都要写一份完整状态快照（任意接受前缀都能提交，回滚靠选槽）。
- 实测（12-10，固定窗口 `Q4D_VERIFY_BENCH`、nsys 无 PDL，30 层合计）：T=1 约 165 µs，T=8 约 755 µs，T=13 约 1105–1187 µs。T=13 每次验证总计约 12.1 ms，GDN 约占 9–10%。
- Codex astra medium 之前的审查（`docs/attempts/deepcost-review-astra.md` 第四节 GDN 一行）指出：
  1. 每行写一份完整 FP32 S 快照：`32×128×128×4 B = 2 MiB/行/层`，T=13 时 30 层合计约 780 MiB 写入（不含卷积历史）；
  2. 默认 NS=8 时，同一 key 头的 Q/K 卷积与归一化被同 cluster 的多个 CTA、以及共享该 key 头的 value 头重复计算；
  3. 输出侧每个 CTA 都通过 DSM 汇集 128 维并计算相同的 `osum`，但只有 writer 需要结果。
  建议的低风险方向：批量预处理 Q/K（每个 key 头只算一次）、只让 writer 做输出归约（其余 CTA 仍参加必要的 cluster 屏障）；若快照写入是首因，再评估"只存检查点 + 提交时重放"（重放成本计入提交）。

## 要做的
在保持逐位一致的前提下降低 T = 5..13 的 GDN 耗时，目标 T=13 GDN 合计 ≤ 750 µs（现约 1150 µs），T=8 ≤ 550 µs（现约 755 µs）。方向不限，例如：
- 去掉 Q/K 预处理与输出归约的重复计算；
- 减少快照写入量（例如只写会被提交用到的部分、按行延迟写、或检查点 + 重放），但必须保证任意接受前缀 a（0..T−1）提交后状态与逐步解码逐位一致；
- 调整 cluster 划分、行间流水，使状态读写与计算更好重叠。
先给出各部分耗时的估算依据（读写字节、指令量），再决定改哪里。

## 约束
- **逐位一致**：每行 GDN 输出、提交后的 S / 卷积历史，与 T=1 路径完全相同；`Q4D_VERIFY_CHECK=1`（T=1..13 logits / 隐藏状态 / 所有前缀提交逐位对拍）必须通过。不能改变浮点运算次序。
- T ≤ 4 的浅路径（`MultiRow` 的浅实例、`RECUR_SLOTS` 环）不能变慢。
- 可被 CUDA graph 捕获；PDL 照现有写法；不新增 host 同步。
- 保留开关回退到现有 kernel（例如 `Q4D_GDN_DEEP_OLD=1`）。
- 说明新增模板实例、SMEM / 寄存器 / cluster 尺寸变化。

## 验证（我来跑）
- `Q4D_VERIFY_CHECK=1 engine/build/q4d_spec $M 64 5 @/tmp/agentp/agent_edit_0.txt`
- `Q4D_VERIFY_BENCH=40 ...`（各 T 验证中位数）
- nsys 无 PDL，`k_gdn_fused_cl` 在 T=8 / 13 的合计
- `bench/agent24.sh /tmp/agentp /tmp/agent_out 1024`、`bench/adapt24.sh`（现：智能体 906.6 / 714.0 / 834.5，原 24 条 579.5 / 411.4 / 413.9）
