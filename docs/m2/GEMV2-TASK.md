# 任务：统一 int8 GEMV（M2 核心 kernel）

为 Qwen4-35B-A3B 自研 decode 引擎写一个新的 GEMV 实现，替换 `engine/src/q4d/gemv.cu` 里的朴素 FP32 版本。只写代码，不要连接服务器（你这里没有 GPU，编译与测试由我在 RTX 5090 上做）。在你的 git worktree 里完成，最后在回复里列出改动文件与需要我测的命令。

## 背景（先读）
- `engine/src/q4d/gemv.cuh`、`gemv.hpp`、`gemv.cu`：现有 GEMV（一个 warp 一行，FP32 激活，按格式在线反量化；`GemvArgs`/`gemv_batch` 接口；`xmode = XM_HCNORM` 时按路乘 RMS 缩放，见注释）。
- `engine/src/q4d/decode.cpp`：调用方式（批量 job 表、专家按设备端 `mat_ids` 选矩阵、`y_scale` 乘路由权重）。
- `docs/proposals/opus.md` §2–§4（权重原样用 GGUF 字节、int8 统一 GEMV、批不变性）、`docs/M1-PROGRESS.md`（当前剖析）、`docs/M0-RESULTS.md`（带宽实测）。
- GGUF 块格式与 ggml 一致：Q8_0（34B/32）、Q4_K（144B/256）、Q5_K（176B/256）、Q6_K（210B/256，**不是 4 字节对齐**）。现有 `dot_q*_K` 是正确的反量化参考。

## 要求
1. **激活量化**：新增 kernel 把 FP32 激活 `x[T][in]` 量化成 q8_1 风格（每 32 个一块：int8 qs[32]、float d = amax/127、float s = d·Σq），与 llama.cpp 的 `quantize_q8_1` 数值一致。
2. **GEMV**：输入 q8_1 激活（T 列，T = 1..8），输出 `y[T][out]`（FP32）。权重整数解码后与 int8 激活做整数点积（`__dp4a` 或 `mma.sync` int8，任选，说明理由），K-quant 的子块尺度/最小值在整数结果上施加（参考 llama.cpp `vec_dot_q4_K_q8_1` 等的做法）。
3. **批不变**：第 t 列的结果必须与 T 无关、逐位相同（整数累加精确；浮点部分按固定顺序）。这是"投机输出 == 不投机输出"的基础。
4. **保持现有能力**：专家 `mat_ids[mat_slot]` 设备端选矩阵、`y_scale` 乘路由权重、`mode` 写入/累加、批量多 job 一次发射、`XM_HCNORM`（每路缩放，可在量化激活时直接乘进去，或在整数结果上按路乘——选一个并保证与参考一致）、长行多 warp 拆分。F32/BF16/F16 权重保持现有 FP32 路径。
5. **性能目标**：对下面这些单 token（T=1）形状，有效带宽尽量接近 1.4 TB/s 以上（当前朴素版只有 0.4–0.9 TB/s）：
   - 专家 gate/up：Q4_K，in 2048、out 512，一次 8+8 个（`mat_ids` 选）+ 共享专家 Q8_0 2048→512 ×2
   - 专家 down：Q5_K，in 512、out 2048，×8 + 共享 Q8_0 512→2048
   - GDN 投影：Q8_0，in 2048、out 12288 + 64
   - HC 降维：Q8_0，in 8192、out 260（`XM_HCNORM`）；HC 升维：Q8_0，in 256、out 8192
   - 输出投影：Q8_0，in 4096、out 2048
   - LM head：Q6_K，in 2048、out 248320
   T=4 时总耗时应明显小于 4×T=1（权重只读一次）。
6. **可测性**：写一个独立基准 `engine/microbench/gemv2_bench.cu`：读入整份 shard1 GGUF 到显存（参考 `engine/microbench/bw_stream.cu` 的读法），按上面的形状取真实张量（用 GGUF 张量表解析，或接受命令行传入偏移/类型），对 T=1/2/4/8 测时间与有效带宽，并做正确性检查：
   - 对照：现有 FP32 `row_dot` 在"先 q8_1 量化再反量化的激活"上的结果，相对误差 ≤ 1e-4；
   - 批不变：T=1 与 T=4/8 的同一列结果逐位相同。
   在 `engine/CMakeLists.txt` 里加目标。
7. 代码风格与现有文件一致（中文注释简洁，说明设计取舍）。不要改 `decode.cpp` 的行为（可以加新接口，接入由我来做）。

## 输出
改动的文件；在回复里写清：选择 dp4a 还是 mma 及理由、每种格式的线程映射、预期带宽、已知风险、我要在服务器上跑的编译与测试命令。
