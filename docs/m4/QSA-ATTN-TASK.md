# 任务：QSA 注意力长上下文提速（flash-decoding 式切分）

只写代码，不要连服务器（这里没有 GPU；编译、对拍、计时由我在 RTX 5090 上做）。在你的 worktree 里完成，回复里列出改动、设计、预期时间、我要跑的命令。

## 先读
- `engine/src/q4d/kernels.cu`：`k_qsa_attn<MultiRow>` 及启动函数 `qsa_attn`（`QSA_MAXC = 2048 + 4`）。
- 调用处：
  - `decode.cpp`（T=1）；
  - `decode_verify.cpp`（T 行，`v_cells_` 行距 `IDX_CELL_STRIDE`）；
  - `mtp.cpp`（MTP 层，只有 tail，`kb = nullptr`）。
- `engine/src/q4d/qsa_idx.cu`（cell 列表的来源：≤ 2051 个可见 cell 时全选，否则选前 512 个池，每池 4 个 cell，再加末尾不满一池的 cell）。
- `docs/MODEL-SEMANTICS.md` 的 QSA 部分。

## 现状
- 网格是 16 个头 × T 行，每块 256 线程（HEAD_DIM = 256）。
- 打分时 8 个 warp 轮流分摊 cell；softmax 之后，每个线程（一个维度）串行遍历全部 n 个 cell 累加 V。
- GQA：16 个查询头共享 2 个 KV 头，同一份 K/V 被 8 个块重复读。
- **实测**（无 PDL，10 层合计）：
  - 短上下文（约 50 个 cell）190 µs；
  - 2K 和 8K 上下文（选中 2048 个 cell）约 2980 µs，也就是每层约 300 µs，是长上下文 T=1 的头号瓶颈（总步长 3.75 → 6.7 ms）。
  - 验证 T=2 时 2480 µs。

## 要求
1. **flash-decoding 式切分**：把每行的 cell 列表切成若干段，每段由一个块处理，写出该段的局部 (m, l, acc[256])，再由合并 kernel 求最终结果。
   - 一个块同时处理同一 KV 头的 8 个查询头，K/V 只读一次。
   - 合并 kernel 负责 `opre`、门控（`sigm(gate)`）、`o` 和 q8_1 量化（`qo`），语义与原 kernel 相同。
   - 段长、每块线程数自选，给出理由；也可以做成参数用环境变量切换，方便我测。
2. **可被 CUDA graph 捕获**：`n_cells` 在设备上，网格必须按最大段数（`QSA_MAXC` 对应的段数）固定发射，多出来的块提前退出。
3. **自洽性**（必须）：同一位置在 T=1 路径和验证第 r 行上，结果必须逐位相同，即投机 == 贪心。也就是说，分段方式和归约顺序只能取决于该行的 cell 列表，不能取决于 T 或行号。
   - 不要求与旧 kernel 逐位相同（求和顺序会变）。我会用和 llama.cpp 的 KL 扫描确认数值质量没有变差。
4. **数值语义**：K/V 仍按 f16 读，分数乘 1/16（= 1/sqrt(256)），用 expf 做指数，最后 acc / l。
5. **覆盖范围**：MultiRow 与单行都要；MTP 的调用（只有 tail）也要能用同一实现。旧 kernel 保留，用 `Q4D_QSA_OLD=1` 回退。
6. **预期**：给出预期 µs。目标：2048 个 cell 时 10 层合计 ≤ 300 µs（T=1），T=2 ≤ 450 µs；短上下文不变慢（必要时短上下文继续走旧路径，以 cell 数为界，但界线必须对 T=1 和验证一致）。

## 验证（我来跑）
- `bench/long_ctx.sh`：长上下文 GPU == GREEDY 与速度
- `Q4D_KL_SWEEP`：和 llama.cpp 的 KL
- `bench/m4_suite.sh`：短上下文 9 组 GREEDY
- nsys 分项
