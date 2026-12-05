# 任务：HC（hyper-connection）混合的延迟与多行优化（M4 P1）

只写代码，不要连服务器（这里没有 GPU；编译、对拍、计时由我在 RTX 5090 上做）。在你的 worktree 里完成，回复里列出改动、设计、我要跑的命令。

## 先读
- `docs/ROADMAP-M4.md`、`docs/M4-PROGRESS.md`、`docs/proposals/ROADMAP-2026-12-06-claude.md`（无 PDL 剖析）、`docs/attempts/roadmap-sol.md` §2。
- 代码：`engine/src/q4d/gemv.cu` 的 `gemv_hc_split_kernel`（HC 降维：Q8_0 [260 或 256 行 × 8192]，按 4 路拆 K，FP32 激活 `xw=R*w`，写 `P[s][r]`），
  `engine/src/q4d/kernels.cu` 的 `k_hc_up_mix`（`lo = silu(Σ_s sc_s P_s / 4)` → `gate = up·lo`（Q8_0 8192×256）→ `mixed = mean_s xw*sc_s*σ(gate)`，
  块内量化 q8_1），`k_hc_combine_ss`；调用处 `decode.cpp::hc_mix`（T=1）与 `decode_verify.cpp::hc_mix_v`（T 行，`HcRows` 行偏移）。
  每步 81 次混合（每层 attn/ffn 各一次 + head 一次）。

## 现状（无 PDL，每个 kernel 串行）
- T=1：split 81×4.5 µs + up_mix 81×5.0 µs + combine 80×1.5 µs ≈ 884 µs/步；权重 ~4.5 MB/次混合，带宽下限 ~2.8 µs/次（~220 µs/步）。
- 验证 T=3：split 563 µs + up_mix 675 µs（各行 CTA 各自重读同一份权重）。

## 要求
1. **多行权重复用**（验证 T=2..4）：同一 tile 的权重读一次，服务 T 行（down 保留 4 路 split-K；up 保留每行各自的 lo / 门控 / 量化次序）。
   **每行结果必须与 T=1 路径逐位相同**（同样的 lane 分工、块内累加与 warp 归约顺序）。目标：T=3 时 split+up_mix ≤ ~1.3× T=1。
2. **T=1 单次混合延迟**：目标从 ~9.5 µs（split+up_mix）降到 ~5–6 µs。可以考虑：split 与 up_mix 融合（需要跨 CTA 汇总 260 个 P：
   线程块 cluster + DSMEM、或常驻网格 + 原子计数的"最后一个块"模式、或其它）、int8 权重副本、更好的访存与驻留。
   优先逐位不变；若融合必须改变归约顺序，单独做成开关并说明（我会用 llama.cpp 对拍与投机 == 贪心两道门判断能否接受）。
3. 保持 PDL（`q4d_launch` + `pdl_sync()`；wait 之前只能读权重）与 CUDA graph 捕获兼容；T=1 路径用模板实例隔离，不能因多行代码变慢。
4. 加一个微基准（真实权重，81 次混合连续发射，T=1..4），给出 split / up_mix / 融合版的时间。

## 输出
改动文件；线程映射、驻留、预期时间、是否逐位相同、风险、命令。
