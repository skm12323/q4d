# 任务：HC 降维 kernel 的访存重排（M4 P2a-C）

只写代码，不要连服务器（这里没有 GPU；编译、对拍、计时由我在 RTX 5090 上做）。在你的 worktree 里完成，回复里列出改动、设计、预期时间、我要跑的命令。

## 先读
- `docs/M4-HEADROOM.md`（剖析，第 2 节 HC split 一行）
- `engine/src/q4d/gemv.cu`：`gemv_hc_split_kernel<MR>`、`gemv_hc_split`，以及 `prefetch_rows`
- `engine/src/q4d/gemv.cuh`：`row_dot` 的 Q8_0 分支，`warp_sum`
- 调用处：`decode.cpp::hc_mix`（T=1）和 `decode_verify.cpp::hc_mix_v`（T 行，blockIdx.z = 行）
- 每步共 81 次混合。权重是 Q8_0，[260 或 256 行 × 8192]，每块 34 字节（f16 d + 32×int8）。

## 现状
- 网格 `((out+3)/4, 4 路, rows)`，256 线程。每行由 2 个 warp 分担一路的 64 个块，每个 warp 处理 32 个块。每次迭代每个 lane 只读 1 个 int8、一个 f16 的 d 和 1 个 x。
- 每次混合：T=1 约 4.5 µs，T=2/3 约 6.9 µs。权重约 2.2 MB，带宽下限约 1.3 µs，所以现在受延迟限制（访存粒度太小，并发度不足）。

## 要求
1. **保持每行结果逐位相同**，也就是同一个 lane 的累加序列不变：
   `s += h2f(d_b) * (float) q_b[lane] * x[b*32+lane]`，b 依次取 part, part+2, ...。
   之后 `warp_sum` 的蝶形顺序不变，最后 `P = acc(part0) + red(part1)`，加法顺序也不变。
2. **只改访存方式**：可以先把一个 warp 要处理的 32 个块（32×34 字节）用宽加载（例如 16 B）批量搬进共享内存或寄存器，再按原顺序做乘加。也可以用 cp.async 双缓冲，或增加每个 CTA 的行数以提高驻留。每个 CTA 处理的行数、网格形状都可以改，只要上面的算术顺序不变。
3. **T=1 和多行（MR，blockIdx.z = 行）两条路径都要做**。多行可以复用同一个 CTA 读到共享内存的权重，但每行的算术顺序仍须相同。T=1 路径用模板实例隔离，不能因为多行代码变慢。
4. **兼容性**：保持 PDL 的规则（`pdl_sync()` 之前只能读权重），保持能被 CUDA graph 捕获。
5. **不要动** `kernels.cu` 里的 `k_hc_up_mix`，我在并行改它。
6. **微基准**：加一个 `engine/tools/hc_split_bench.cpp`（或在现有 `gemv8_bench.cpp` 里加一个模式），用真实 GGUF 的 HC 权重或同尺寸随机 Q8_0，连续发射 81 次，T=1..4。分别报新旧 kernel 的平均 µs，并逐位比较新旧输出（memcmp）。
7. 给出预期时间。目标：T=1 ≤ 2.5 µs 每次，T=3 ≤ 3.5 µs 每次。

## 验证（我来跑）
- 微基准
- `q4d_bench`：T=1 输出文本与改动前逐字节相同
- `bench/m4_suite.sh`：每组都要 SPEC == GREEDY、GPU == GREEDY
- `nsys` 分项：用 `tools/nsys_graph_breakdown.py`
