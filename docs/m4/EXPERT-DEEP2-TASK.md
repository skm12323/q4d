# 任务：深验证（T=5..13）专家 kernel 提速（逐位一致）

只写代码，不要连服务器（这里没有 GPU；编译、对拍、计时由我在 RTX 5090 上做）。在你的 worktree 里完成，回复里列出改动、设计、预期收益、我要跑的命令。

## 背景
- 引擎：Qwen4-35B-A3B（40 层，每层 256 个路由专家取 top-8 + 1 个共享专家，FF_EXP=512，N_EMBD=2048）单路投机解码。验证一次前向 T 行（T ≤ 13，`VMAX_DEEP`）。T ≥ 5 走"深验证"路径：`decode_verify.cpp:252` 起 `deep_moe` 分支。
- 每层顺序：`gate_router`（`kernels.cu` 的 `k_gate_router3_deep`：门控 logits + top-8 + 并集 + 任务表 `DeepExpertTasks`）→ `run2(gu)`（gate/up，`k_expert_gemv_deep_groups<false,…>`）→ `swiglu_umap`（激活 + q8_1 量化）→ `run2(dn)`（down，`k_expert_gemv_deep_groups<true,…>`）→ `hc_combine_ss`（读 `u_yd_`，按 umap 加权汇总）。
- 代码：`gemv.cu` 1106–1130（tile 尺寸）、1439–1712（`expert_stripe_deep`、`dp_expert_v3_deep`、打包）、1755–1825（`k_expert_gemv_deep_groups`）、1986–2011（`launch_expert_deep_groups`）；任务表在 `kernels.cu` 2931–2952；`gemv.hpp` 79–90（`DeepExpertGroup`：每条任务 = 一个并集槽 + 最多 4 个命中行，4 bit 一个行号）。
- 权重格式：路由 gate/up Q4_K（每行 1152 B，512 行 × 2 个矩阵 = 1.18 MB/专家），down Q5_K/Q6_K（按层，每行 352/420 B，2048 行 = 0.72/0.86 MB/专家）；共享专家 Q8_0（gate/up 各 1.1 MB，down 1.1 MB）。
- 现状结构：每个 CTA 256 线程（8 warp），单线程 `cp.async.bulk` 双缓冲（2 级），tile = gate/up 8 行（9.2 KB）、down 16 行（5.6/6.7 KB）、共享 gate/up 4 行 / down 8 行；每个 warp 一次算一行、对该任务的所有命中行（≤4）累加；路由任务按"同一任务的条带相邻 CTA"排（`VAR=2`），工作 CTA 数 = `wmul × 估计任务数 × stripes`（T ≤ 8 ×1.25，T ≥ 9 ×2）；共享专家按 8 行一块（`SHT=8`）。
- 命中超过 4 行的专家会拆成多条任务，**每条任务各自重读一遍该专家的全部权重**。

## 实测（nsys 无 PDL，固定窗口 `Q4D_VERIFY_BENCH`，代码类提示，短上下文）
每次验证前向 40 层合计（µs）：

| T | 验证总 | 专家 gate/up + down | 门控路由 | 并集（平均专家数/层） |
|---|---|---|---|---|
| 6 | 6981 | 1891 | 439 | 25.6 |
| 9 | 8971 | 2516 | 537 | 32.6 |
| 12 | 10571 | 3107 | 603 | 36.6 |

单层：T=6 gate/up 24–31 µs、down 20–21 µs；T=12 gate/up 39–47 µs、down 33–39 µs。
按权重字节估算的带宽下限（并集 × 每专家字节 + 共享专家，按 1.7 TB/s）：T=6 gate/up ≈ 19 µs、down ≈ 13 µs；T=12 gate/up ≈ 26 µs、down ≈ 18 µs。即现在只到下限的 55–70%（down 更差），T=12 两个 kernel 合计每层比下限多约 35 µs（40 层约 1.4 ms，占验证 13%）。

ncu（锁基频、冷缓存，绝对时间偏大约 1.5 倍，只看比例）：
- gate/up（网格 870 / 1401，动态 SMEM 38912 B）：受 SMEM 限制每 SM 只能 2 个 CTA，理论 / 实际占用 33% / 31%；DRAM 吞吐 40–57%，SM 吞吐 40–49%，每条发射指令 7–8 个周期。
- down（网格 1066 / 1700，SMEM 16 KB，每 SM 5 个 CTA）：DRAM 吞吐只有 26–34%，SM 吞吐 47–68%（T=12 更高），每条发射指令 13 个周期 → **down 主要受指令 / 延迟限制而不是带宽**。down 每行只有 2 个超块（512 个权重），每个 lane 每命中行只做 4 次 dp4a，然后每行每命中行一次 `warp_sum`（5 次 shuffle），归约开销比点积还大。
- 门控路由：网格 64 / 96，单次 17–24 µs，DRAM 5–7%（另一个任务处理，这里不用管）。

可能的逐位一致降指令手段（自己核实）：IEEE 加法满足交换律，`warp_sum` 的 xor 蝶形归约可以把多个命中行"转置"着做（第一步 offset 16 时低半 warp 留 a 发 b、高半 warp 留 b 发 a，每个 lane 算 `x_L + x_{L^16}` 与原来同一对操作数），4 个命中行从 20 次 shuffle 降到约 6 次，而每个输出的加法树不变。

## 要做的
在保持逐位一致的前提下，把 T=5..13 的专家部分（gate/up + swiglu + down）压到接近带宽下限。目标：T=12 两个 kernel 每层合计 ≤ 55 µs（现约 80），T=6 ≤ 38 µs（现约 47）；T ≤ 4 路径（`k_expert_gemv`）不许变慢（最好不动）。先给出各部分耗时的估算依据（字节、在途字节、CTA 波次、尾部），再决定改哪里。可考虑（自己判断）：
1. **一个专家只读一遍权重**：命中 > 4 行时不要拆成多条重读权重的任务（任务记录可以加宽，例如行号位图 `uint16_t mask` + 槽号；计算时按 ≤4 / ≤8 / ≤13 选实例，或在 CTA 内对同一 tile 分批算多组行）。
2. **更深的流水 / 更多在途字节**：2 级 × 小 tile 可能不足以掩盖 DRAM 延迟；可试 3–4 级、更大的 tile、或持久化 CTA（固定网格，按原子计数领 tile）以消除波次尾部。
3. **gate/up → down 融合或重叠**：down 的权重不依赖 gate/up 的结果（只依赖任务表），可在 gate/up 的尾部提前预取；或者单个 kernel 内用每个专家的完成计数器让 down 的 CTA 等该专家的 gate/up 条带全部完成（注意死锁：等待方不能占满 SM 而让被等方无法调度），同时把 `swiglu_umap`（激活 + 量化）融进去。现有 `Q4D_FUSE=1` 的 down 融合 SwiGLU 路径可以参考（默认关闭）。
4. 共享专家与路由专家的排布、`SHT`、工作 CTA 数公式，按新结构重新定。

## 约束
- **逐位一致**：每个输出元素（gate/up 的 `u_ge_`/`u_ue_`、down 的 `u_yd_`，以及共享专家与标量门控的输出）的计算必须与现在完全相同：同样的 q8_1 激活、同样的每 lane 部分和划分、同样的 `warp_sum` 归约次序与 `__fmaf_rn` 次序（见 `dp_expert_v3_deep`、`dp_q8_0_deep`、共享 gate/up 的双 warp 合并 `red[t*8+warp]`）。换句话说：可以改"谁算、何时算、权重怎么搬"，不能改"一个输出是怎么累加出来的"。`Q4D_VERIFY_CHECK=1`（T=1..13 logits / 隐藏状态 / 所有前缀提交逐位对拍）必须通过，端到端 GPU == GREEDY、SPEC == GREEDY。
- 可被 CUDA graph 捕获（网格大小在捕获时固定；实际任务数只在设备端可知，见现有做法）；PDL 照现有写法（`pdl_sync()`；若要提前预取权重，只能预取不依赖前一个 kernel 输出的数据，且任务表本身来自更早的 kernel，请说明可见性依据）；不新增 host 同步。
- 注意 `.shared::cluster` 形式的 `cp.async.bulk` 会让驱动把设备栈抬到约 3.4 GB（12-09 查过），只能用 `.shared::cta`；不要设 `cudaLimitStackSize`。
- 显存：深验证 Decoder 建好后 96K 上下文只剩约 3 GB，新增缓冲请控制在几 MB 内。
- 保留开关回退：`Q4D_EXPERT_DEEP2=0` 回到现在的任务表 kernel（`Q4D_EXPERT_DEEP_OLD=1` 等已有开关保持原义）。
- 说明新增模板实例、SMEM / 寄存器 / 网格尺寸。
- 主要改 `gemv.cu` / `gemv.hpp`、`kernels.cu`（任务表）、`decode_verify.cpp`（调用处），`decode.cpp` / `decode.hpp` 里分配缓冲。

## 验证（我来跑）
- `Q4D_VERIFY_CHECK=1 engine/build/q4d_spec $M 64 5 @/tmp/agentp/agent_edit_0.txt`（及 multi / quote / 代码提示）
- `Q4D_VERIFY_BENCH=20`（T=1..13 固定窗口验证耗时）+ `bench/nsys_vbench.sh` / `bench/vbench_split.py`（nsys 按 T 分类）
- `bench/agent24.sh`（智能体 edit/quote/multi）、`bench/adapt24.sh`（原 24 条），全部 GPU == GREEDY
