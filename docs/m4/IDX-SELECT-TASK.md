# 任务：降低 QSA 索引器选块与打分的成本（长上下文 M4）

只写代码，不要连服务器（这里没有 GPU；编译、对拍、计时由我在 RTX 5090 上做）。在你的 worktree 里完成，回复里列出改动、设计、预期收益、我要跑的命令。

## 背景
- 引擎：Qwen4-35B-A3B 单路解码，10 个 QSA 层（3,7,…,39）各有一个索引器：每 4 个 token 一个池（`KPOOL=4`），每层每步给所有已凑满的池打分（`k_idx_score`），选出分数最高的 512 个池（2048 个 cell），加上未凑满的尾部 cell，交给稀疏注意力。代码全部在 `engine/src/q4d/qsa_idx.cu` / `qsa_idx.cuh`，常量在 `common.hpp`（`IDX_TOPK=2048`、`IDX_CELL_STRIDE`、`IDX_COUNT_STRIDE`），`IDX_MAX_POOLS=32768`（128K 上下文）。
- 调用方：T=1 在 `decode.cpp:315`，深验证（T 行，T≤13）在 `decode_verify.cpp:244`（`rows=T`，每行位置 `pos_n[0]+r`），MTP 在 `mtp.cpp:285/349`。
- 现在的选块 `k_idx_select_rs`：每行**一个** CTA（1024 线程，`PER=IDX_MAX_POOLS/1024=32` 个键/线程），4 轮 8 位基数选择，每轮共享内存原子直方图 + `t==0` 串行扫 256 个桶，最后两次块内前缀和，按**池编号升序**输出被选池的 cell。
- 实测（nsys 无 PDL，10 层合计，每次前向）：

  | | 32K | 96K |
  |---|---|---|
  | T=1 选块 | 215 µs | 269 µs |
  | T=13 选块 | 259 µs | 313 µs |
  | T=6 打分 | — | 296 µs |
  | T=13 打分 | 214 µs | 621 µs |

  32K 时选块每层 21.5 µs，而 96K 时也只有 27 µs，说明大头是**固定开销**而不是数据量。我的初步判断（请自己核实）：
  1. `t==0` 串行扫 256 桶 × 4 轮（每次依赖的共享内存读），估计每轮约 3 µs；
  2. 分数是 `sum relu(dot)/sqrt(128) ≥ 0`，第一轮（符号 + 7 位指数）几乎所有键落在 1–3 个桶里，共享内存原子同址冲突严重；
  3. `key[32]` 在 `__launch_bounds__(1024)`（每线程最多 64 寄存器）下可能溢出到 local memory；循环按 `PER` 而不是按 `nv` 走；
  4. 单 SM 读 9.6 万字节、做全部原子，到 256K（6.4 万池）时会更慢。
- 多行打分 `k_idx_score<true>`：每个 warp 只为**一行**打一个池，T 行就把同一个池化键读 T 遍、启动 T 倍的 warp；T=13 是 T=1 的约 4–5 倍。

## 要做的
在保持逐位一致的前提下：
1. **选块**：目标 96K 时 T=1 选块 10 层合计 ≤ 60 µs（现 269），T=13 ≤ 90 µs（现 313），32K 也要同样大幅下降；8K–16K（`nv` 刚超过 512）不能变慢；`nv ≤ 512` 的全选路径保持现状。方向不限，例如：
   - 每行用多个 CTA（thread block cluster + DSM 汇总直方图，或其他不需要 host 同步、可被 graph 捕获的多块方案），每个 CTA 负责连续一段池；
   - 去掉串行桶扫描（warp 级后缀和找阈值桶）；
   - 先求键的 min/max，从最高的不同位开始取位，避开全冲突的轮次；当阈值桶的计数恰好等于剩余名额时提前结束；
   - 避免寄存器溢出。
   希望能顺便支持 `IDX_MAX_POOLS=65536`（256K 上下文）而不需要再改结构（不必真改常量，说明怎么改即可）。
2. **多行打分**：目标 T=13 打分在 96K 时 ≤ 200 µs（现 621），T=6 ≤ 150 µs（现 296）。例如一个 warp 读一次池化键、为所有 T 行打分（各行的点积与头求和次序必须与现在完全一样）。T=1 打分不能变慢。

先给出各部分耗时的估算依据（字节、指令、同步次数），再决定改哪里。

## 约束
- **逐位一致**：输出的 cell 列表（集合**和顺序**：被选池按编号升序，每池 4 个 cell，然后是尾部 `p, p-1, …`）与 `n_cells` 必须与现在的 `k_idx_select_rs` 完全相同；打分结果 `score[j]` 逐位相同。被选集合的定义：分数降序、同分时池编号小者优先的全序下前 `ntop` 个。注意分数可能有大量相同值（例如 0）。`Q4D_VERIFY_CHECK=1`（T=1..13 logits / 隐藏状态 / 所有前缀提交逐位对拍）必须通过。
- 可被 CUDA graph 捕获；所有长度仍从设备端 `pos_n` 推出（graph 里 `nv` 每步变化）；PDL 照现有写法（`pdl_sync()` 在 kernel 开头；cluster kernel 的启动方式请看 `launch.cuh` 里已有的 cluster 用法，例如 GDN 的 `k_gdn_fused_cl`）；不新增 host 同步。
- 保留开关回退到现有 kernel：`Q4D_IDXSEL_OLD2=1` 回到现在的 `k_idx_select_rs`，`Q4D_IDXSCORE_OLD=1` 回到现在的打分（已有的 `Q4D_IDXSEL_OLD=1` 双调排序开关保持不变）。
- 说明新增模板实例、SMEM / 寄存器 / cluster 尺寸。
- 只改 `qsa_idx.cu` / `qsa_idx.cuh`（必要时 `launch.cuh`），调用方接口尽量不变。

## 验证（我来跑）
- `Q4D_VERIFY_CHECK=1 engine/build/q4d_spec $M 64 5 @/tmp/agentp/agent_edit_0.txt`，以及 32K / 96K 长提示（`/tmp/ctlp/ctl_code_32k.txt`、`ctl_code_96k.txt`）上的同样对拍
- 新旧选块在随机 / 大量同分 / 递增递减分数上的独立对拍（若你写了单元测试程序，放在 `engine/microbench/`，我来编译运行）
- nsys 无 PDL：`k_idx_select*` / `k_idx_score*` 在 32K / 96K、T=1 / 6 / 13 的合计
- `bench/ctl_len.sh`（2K–96K 速度）
