# 任务：深验证（T ≥ 5）的稠密 GEMV 与专家改用 int8 tensor core（mma）

只写代码，不要连服务器（这里没有 GPU；编译、对拍、计时由我在 RTX 5090 上做）。在你的 worktree 里完成，回复里列出改动、设计、预期、我要跑的命令。

## 背景
- 深验证（查找草稿，T 最多 13 行）已合入：`docs/attempts/deepverify-astra.md`（第一版）、`docs/attempts/deepcost-gemini.md`（降本版），结果见 `docs/M4-PROGRESS.md` 的 P4 各节。
- nsys（无 PDL，verify 每次 graph 发射）T=4 → T=13 的分项（µs）：专家 1822 → 4355（每行 +281），**稠密 GEMV（含 LM head）1746 → 3737（每行 +221）**，HC split 831 → 1511，GDN 419 → 1111，路由 368 → 794，up_mix 613 → 909。
- 稠密权重各行共用，按字节算行数增加几乎不该加时间；现在每多一行就要对每个权重字节多做一份 dp4a 点积，T ≥ 8 时稠密层和专家都变成**计算受限**。int8 mma（`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`，sm_120 支持）一条指令算 8 行，正好对症；浅路径（T ≤ 4）受搬运限制，mma 帮不上，不要动浅路径的性能。

## 要做的
1. **稠密 GEMV（`k_gemv2`，Q8_0 权重，激活 q8_1）在 T ≥ 5（或你认为合适的阈值）时用 int8 mma**：权重块作 A（16 个输出行 × 32 个 k），T 行激活作 B（32 × 8，T > 8 用两组），int32 累加器即每个 32 值块的精确整数点积，然后按块乘 `d_w × d_x` 浮点累加。LM head（Q6_K）若可行也一起做；不可行就说明。
2. **专家（深验证专家 kernel `k_expert_gemv_deep`，Q4_K / Q5_K / Q6_K 与共享专家 Q8_0）**：同样在命中行多时用 mma，以子块（32 值）为单位求整数点积再乘尺度。
3. **算术一致性（硬约束，注意）**：现在的 `dp_q8_0` 是每个 lane 算 4 个元素的 `dp4a`，各自转 float 做 FMA，最后 warp 归约；mma 一次给出 32 值的整数和，浮点舍入位置不同，**无法与现在的算术逐位相同**。我们的硬约束是"**T=1 路径与验证第 r 行逐位相同**"，不要求与当前版本或 llama.cpp 一致。所以允许、并且要求：
   - 把**所有用到这些权重的路径**（T=1 解码、浅验证 T=2..4、深验证、MTP 层若共用同一函数则一并）统一成同一种算术：每个块（Q8_0 为 32 值；K-quant 为每个子块）先求**精确整数点积**（T=1 / 浅路径可以用 dp4a + warp 内整数归约实现，整数加法顺序无关、结果精确），再做一次浮点缩放，块之间的浮点累加顺序在所有路径中相同；
   - 这样 T=1 与各 T 的每一行仍逐位一致，`Q4D_VERIFY_CHECK=1` 必须通过；
   - 输出文本会与当前版本略有不同，我会用 teacher forcing 的 KL 扫描（`Q4D_KL_SWEEP`，对 llama.cpp）确认质量不变差。
   - 用开关回退到当前算术与实现（如 `Q4D_MMA=0`），方便 A/B。
4. 浅路径（T ≤ 4）不能变慢：如果统一算术让 T=1 / 浅路径的 dp4a kernel 变慢（多了整数归约），请尽量把开销压到可忽略，并说明预期。

## 约束
- 可被 CUDA graph 捕获，PDL 照现有写法。
- 说明寄存器 / 共享内存占用、新增模板实例数。

## 验证（我来跑）
- `Q4D_VERIFY_CHECK=1 Q4D_NO_GPULOOP=1 engine/build/q4d_spec $M 32 3`（新旧两种算术各跑）
- `bench/m4_suite.sh engine/build/q4d_spec A`（浅路径速度）、`bench/adapt24.sh`
- `bench/agent24.sh /tmp/agentp /tmp/agent_out 1024` + `python3 tools/verify_by_t.py /tmp/agent_out/*.log`
- KL：`Q4D_KL_SWEEP=128 Q4D_LLAMA_REF=1 engine/build/q4d_spec $M 128 3 "@/tmp/longp/en_2k.txt"` 等，对比改动前
