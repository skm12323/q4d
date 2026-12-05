# 任务：专家 GEMV 提速（gemv2 的 MoE 形状）

为 Qwen4-35B-A3B 自研 decode 引擎优化 `engine/src/q4d/gemv.cu` 里的 int8 GEMV（`k_gemv2`）在 **MoE 专家形状**上的带宽利用率。只写代码，不要连接服务器（你这里没有 GPU，编译与测试由我在 RTX 5090 上做）。在你的 git worktree 里完成，最后在回复里列出改动文件、设计说明与我要跑的命令。

## 背景（先读）
- `engine/src/q4d/gemv.cu`、`gemv.hpp`：`Gemv2Args`、`gemv2_batch`、`k_gemv2<T>`、`dp_q45_K`、`dp_q8_0`、`dp_q6_K`、`gemv2_wpr`。
  当前映射：一个 warp 处理一行（K-quant 时 `wpr = gemv_wpr(in/2)` 个 warp 分担一行），块 8 个 warp；批量 job 用 `block0` 前缀和定位；
  专家矩阵由设备端 `mat_ids[mat_slot]` 选择；`y_scale` 乘路由权重；`skip_neg` 时 `mat_ids[mat_slot] < 0` 整个 job 跳过。
  `k_gemv2` 现在是普通 `<<<>>>` 发射（没有 PDL）。其他 kernel 用 `launch.cuh` 的 `q4d_launch` + `pdl_sync()`（griddepcontrol）。
- `engine/src/q4d/decode.cpp`（`build_batches`、T=1 路径）与 `engine/src/q4d/decode_verify.cpp`（M3 T 行验证：MoE 用专家并集表，
  每个并集槽一个 job、算全部 T 列，`skip_neg = 1`，down 用逐列路由权重 `y_scale_stride = 1`）。
- `engine/microbench/gemv2_bench.cu`：真实 GGUF 张量的基准 + 正确性检查（`bits` = 第 t 列与单列运算逐位相同；`rel_L2` 对照 FP32 参考）。
- `docs/M3-PROGRESS.md`：verify 剖析；`docs/M2-PROGRESS.md`、`docs/attempts/gemv2-sol.md`：gemv2 的来历。

## 现状（5090，gemv2_bench，cold L2，含发射开销）
| case | 内容 | 权重字节 | T=1 | T=2 | T=4 |
|---|---|---|---|---|---|
| gate_up | 8×(gate+up) Q4_K 2048→512（mat_ids）+ 共享 gate/up Q8_0 2048→512 | 11.7 MB | 24.6 µs（0.48 TB/s） | 26.6 | 30.7 |
| down | 8× Q5_K 512→2048（mat_ids, y_scale）+ 共享 Q8_0 512→2048 | 6.9 MB | 18.4 µs（0.37 TB/s） | 22.5 | 28.7 |

在整步 decode 的 graph 里，这两个 kernel 每层各一次（40 层），合计约 1.1 ms/token（T=1 一步约 4.7 ms）。
带宽上限约 1.6–1.7 TB/s（流式实测）。down 的问题最明显：in=512 时每行只有 2 个 Q5_K 超块，一个 warp 一行，每 lane 在途只有几个 4B 读。

## 要求
1. **目标**：gate_up 与 down 在 T=1 时尽量接近 1.2 TB/s 以上（gate_up ≤ ~11 µs，down ≤ ~7 µs，cold L2 计时口径同上）；T=2..4 时间增长尽量小（权重只读一次）。
2. **批不变（硬性）**：第 t 列结果必须与 T 无关、逐位相同（bench 的 `bits OK`）。这是"投机输出 == 不投机输出"的基础。
3. **数值**：`rel_L2 ≤ 1e-4`。**强烈希望**与当前 gemv2 的输出逐位相同（每行内的累加顺序、warp 归约顺序不变，只改"哪个 warp 算哪几行 / 读取怎么排"），
   这样 decode 不必重新对齐 llama.cpp。如果你改了归约顺序，必须在回复里明确说明。
4. **保持接口与能力**：`Gemv2Args` / `gemv2_batch` / `gemv2` / `gemv2_blocks` 的调用方式不变（可以加字段，默认值保持旧行为）；
   `mat_ids`、`y_scale`（含 `y_scale_stride`）、`mode`（写/累加）、`r0/nrows` 行切片、`y_stride`、`skip_neg`、`XM_HCNORM`（Q8_0）全部保留。
   其他形状（gdn、hc_down、hc_up、out_proj、lm_head）**不得变慢**（可以不动它们的路径）。
5. **可选**：给 gemv2 加 PDL（用 `q4d_launch` 发射，`pdl_sync()` 之前只能读静态 job 表和稠密权重——可以先把稠密权重预取进 L2；
   `mat_ids`、`qx`、`y`（累加）、`y_scale` 必须在 wait 之后读）。专家矩阵地址依赖路由结果，不能在 wait 前预取。注意 graph 捕获下 PDL 已在其他 kernel 上使用。
6. **基准扩充**：在 `gemv2_bench.cu` 加两个 case，模拟 verify 的并集表：
   - `gate_up_union`：32 个并集槽（gate/up 各 32 个 job，`skip_neg = 1`，其中 20 个 `mat_ids` 有效、其余 -1）+ 共享 gate/up，T=2..4；
   - `down_union`：32 个槽的 down（`skip_neg`，`y_scale_stride = 1` 逐列权重）+ 共享 down。
   同样做 `bits` 与 `rel_L2` 检查（无效槽不写输出）。
7. 代码风格与现有文件一致（中文注释简洁，说明设计取舍）。不要改 `decode.cpp` / `decode_verify.cpp` 的行为。

## 可以考虑的方向（不限）
- 一个 warp 处理多行（R 行）并把各行的权重读提前发出（in=512 时完全展开 2 个超块），提高在途字节；
- 更宽的读（16B/lane）并重排 lane→元素映射（注意 Q6_K/Q8_0 块只保证 2B 对齐；Q4_K 144B、Q5_K 176B 块是 16B 对齐的倍数——请核实）；
- 激活（q8_1）放 smem 或寄存器复用，减少对 L1 的重复读；
- 块大小 / 每块行数按形状选择；
- PDL。

## 输出
改动的文件；在回复里写清：线程映射、每 lane 在途字节估算、是否与旧版逐位相同、预期时间、已知风险、我要在服务器上跑的编译与测试命令
（形如 `cmake --build engine/build --target gemv2_bench && engine/build/gemv2_bench <shard1.gguf> 20 down`）。
