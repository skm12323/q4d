# 任务：引擎支持 1M 上下文（1M 方案第 ② 步：索引器扩容 + 显存瘦身）

只写代码，不要连服务器（这里没有 GPU；编译、对拍、计时由我在 RTX 5090 上做）。在你的 worktree 里完成，回复里列出改动、设计、显存账、我要跑的命令。

## 背景
- 引擎现在最多 128K 上下文：`qsa_idx.cuh` 的 `IDX_MAX_POOLS = 32768`（每池 4 cell）。模型训练上限 1M（1048576）。
- 已完成：base KV 可放 pinned 主机内存（llama 补丁 `LLAMA_KV_HOST=1/2`；`=2` 时 llama 的索引器缓存也在主机），解码 / 验证经 GPU 热区缓存读 base KV（`kv_cache.cu`，Codex 版）；llama 预填充按查询分块（`QWEN4_QSA_QCHUNK=256`），1M 深度 ubatch 4096 可跑。96K 端到端（主机 KV + 分块 + ub4096 + 缓存）：解码 412 tok/s（显存 KV 421），逐位一致。
- 与容量相关的位置：
  - `IDX_MAX_POOLS` 用于分数缓冲行距（`decode.cpp:54`、`decode_verify.cpp:19` 的 `SSC`、`mtp.cpp:81/146`、`qsa_idx.cu` 各 kernel 的 `score += rr * IDX_MAX_POOLS`）、`decode.cpp:250` 的上限检查、`spec_loop.cpp:85`、`q4d_spec.cpp:187-188`。
  - 选块 kernel：默认 `k_idx_select_cluster`（`qsa_idx.cu` 约 353 行起，8 CTA cluster，键放共享内存 `keys[32*GroupsPerCTA]`，`GroupsPerCTA = IDX_MAX_POOLS/(8*32)`，静态断言 `GroupsPerCTA <= 256`）——直接把 `IDX_MAX_POOLS` 改成 262144 会编译失败（静态共享内存超限）；回退 kernel `k_idx_select_rs`（`PER = IDX_MAX_POOLS/1024` 个键放寄存器）也会爆寄存器。
  - 索引器打分 `idx_score` / 多行 `k_idx_score_tiled` 读池化键：池 j 的池化键在 cell `4j+3` 那一行的后半（`idx_row(ibase, n_base, itail, 4j+3) + IDX_DIM`，行宽 256 f16，前半是 raw 键）。base 部分来自 llama 的索引器缓存（`idx_base_`）。1M 时这份缓存每层 512 MiB、10 层 5 GiB，放显存装不下，放主机（`LLAMA_KV_HOST=2`）则每步要跨 PCIe 读 262144 个池化键（每层 64 MiB）。
  - MTP（`mtp.cpp`）有自己的 KV 与索引器缓存（每 cell 2 KiB + 512 B），按 `max_ctx = N + n_gen + 64` 分配在显存，1M 时约 2.5 GiB；它每个草稿步也对自己的全部池打分 / 选块。
- 显存：32 GB 卡，模型权重约 23.3 GB，llama 的计算缓冲（1M、ub4096 分块时）约数 GB，且预填充后仍保留。96K 时引擎 Decoder 建完后约剩 3.5 GB。

## 要做的
让 `q4d_spec` 能在 256K、512K、1M 提示上跑通解码（主机 KV 配置：`LLAMA_KV_HOST=2 QWEN4_QSA_QCHUNK=256 Q4D_UBATCH=…`），保持逐位一致，速度尽量高，≤128K 默认路径不变：
1. **容量常量**：把缓冲 / 行距用的上限扩到 262144 池（1M），但不要让 ≤128K 的路径变慢或多占显存（例如按实际 `max_pools` 分配；选块 kernel 按运行时池数选择实现）。
2. **大池数选块**：支持最多 262144 池，输出与现选块完全相同（集合 + 池编号升序 + 尾部）。可以给 `idx_select` 加 `max_pools` 参数，在池数 ≤ 32768 时继续用现 kernel，超过时用新的多块 kernel（例如 16 CTA 的非 portable cluster、键放寄存器 / 全局，或其他办法）。给出独立对拍程序（`engine/microbench/`，含 CPU 参考：分数降序、同分编号小优先取前 512），覆盖 nv 到 262144、大量同分。
3. **池化键紧凑副本**：attach 时把 base 中已完整的池（`4j+3 < n_base`）的池化键（128 个 f16）收集成 GPU 上的紧凑数组（每层 `n_pools × 256 B`，1M 时每层 64 MiB），打分对这些池读紧凑数组、其余池仍按原方式读 tail（idx_prep 池化时读 base raw 键的少数行可以照旧经 UVA 读主机）。值逐位相同。这样 llama 的索引器缓存可以放主机（`LLAMA_KV_HOST=2`）。
4. **MTP 的 1M**：MTP KV / 索引器缓存的显存要可控（例如放 pinned 主机经 UVA 读、或其他方式；MTP 只影响草稿质量不影响正确性，但不要改变它在 ≤128K 时的行为）。
5. **显存账**：给出 1M 时各部分显存估算（Decoder 缓冲、验证缓冲、KV 缓存、紧凑池化键、MTP、llama 计算缓冲等），以及装不下时的降级顺序（例如深验证退浅验证、减小 KV 缓存池数、减小 ubatch）。
6. `q4d_spec` 的上限检查改为按新容量。

## 约束
- **逐位一致**：`Q4D_VERIFY_CHECK=1`（T=1..13）在 32K（主机 KV + 紧凑池化键）必须通过；长提示上 GPU 循环 GPU == GREEDY。
- 可被 CUDA graph 捕获；PDL 照现有写法；不新增每步的 host 同步。
- ≤128K、KV 在显存的默认配置：数值与速度不变（`bench/ctl_len.sh` 不变）。
- 保留开关回退（如 `Q4D_IDX_COMPACT=0`）。

## 验证（我来跑）
- 选块对拍程序（nv 到 262144）
- `LLAMA_KV_HOST=2 QWEN4_QSA_QCHUNK=256 Q4D_UBATCH=2048 Q4D_VERIFY_CHECK=1 q4d_spec $M 64 5 @ctl_code_32k.txt`
- 256K / 512K / 1M 提示（由 ctl 提示拼接）上 `q4d_spec $M 256 5`：预填充时间、解码 tok/s、GPU == GREEDY、峰值显存
- 默认配置 `bench/ctl_len.sh` 与智能体基准不变
