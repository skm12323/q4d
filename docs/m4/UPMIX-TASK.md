# 任务：HC up_mix 的访存重排（M4 下一阶段第 1 项）

只写代码，不要连服务器（这里没有 GPU；编译、对拍、计时由我在 RTX 5090 上做）。在你的 worktree 里完成，回复里列出改动、设计、预期时间、我要跑的命令。

## 先读
- `docs/M4-STATUS-2026-12-06.md` §3、§4
- `engine/src/q4d/kernels.cu`：`k_hc_up_mix<MR, DPW>` 及启动函数 `hc_up_mix`
- `engine/src/q4d/gemv.cu`：`gemv_hc_split_kernel`（sol 版，已合并）和 `hca::split_kernel`（astra 版）。这是同类做法的参考：权重用 16 B `cp.async` 在 `pdl_sync()` 之前搬进共享内存，再按原 lane 顺序累加。
- 调用处：`decode.cpp::hc_mix`（T=1）、`decode_verify.cpp::hc_mix_v`（T 行，`HcRows` 行偏移）

## 现状
- up_mix 每次混合做三件事：
  1. 由 P 和 ss 算 `lo = silu(Σ_s sc_s P_s / 4)`（256 个）；
  2. `gate = up · lo`，up 是 Q8_0，8192 行 × 256；
  3. `mixed[d] = mean_s xw*sc_s*σ(gate)`，块内量化成 q8_1。
- 每块负责 32 个 d：T=1 / T=2 是 1024 线程，每个 warp 一个 d 的 4 路；T≥3 是 512 线程，每个 warp 2 个 d。
- 时间（30+ 层合计 81 次，无 PDL）：T=1 406 µs（约 5.0 µs/次），T=2 398，T=3 591，T=4 609。
- 权重每次约 2.2 MB，带宽下限约 1.3 µs/次。
- 内层循环里每个 lane 每次只读 1 个 int8 加一个 f16 的 d，这正是 split 改造前的模式。

## 要求
1. **权重用宽加载先搬进共享内存或寄存器**（cp.async，在 `pdl_sync()` 前发起），再按原顺序计算。**每个 d 的算术顺序必须与原来相同**：
   - `g += d_b * q_b[lane] * lo[b*32+lane]`，b = 0..7；
   - xor 蝶形 warp 归约；
   - 按 s = 0..3 依次累加 `m += xw*sc*σ(g)`；
   - `mixed = m/4`；
   - q8_1 量化以 32 个 d 为一组，组的划分不变。

   这样 `mixed`、`v`、`qm` 都逐位相同。
2. **T=1 路径**：目标 ≤ 2.8 µs/次。可以改每块的 d 数、线程数、网格形状，也可以让 lo 的计算与权重搬运重叠。
3. **T=2..6 路径**：目标 T=3 ≤ 3.5 µs/次。注意后续会把最大验证行数扩到 6，所以要支持 rows = 2..6。
   - 可以共用一份共享内存权重服务多行；以前试过的"每 warp 串行多行"没有收益，原因是 L2 已命中，代价在延迟和 wave 切分。
   - 也可以每行各自一个块但用宽加载。
   - 选 5090 上最快的方案；拿不准时把几种都实现出来，用环境变量切换。
4. **兼容性**：
   - 保持 PDL（`pdl_sync()` 之前只能读权重）和 CUDA graph 捕获兼容；
   - T=1 路径用模板实例隔离；
   - 原 kernel 保留，用环境变量 `Q4D_UPMIX_OLD=1` 回退。
5. **微基准**：加 `engine/tools/upmix_bench.cpp`（参考已有的 `hc_split_bench.cpp`），用同尺寸随机 Q8_0 权重和随机输入，每张 graph 连续 81 次，T=1..6。报新旧平均 µs，逐位比较 `mixed`、`v`、`qm`。
6. 给出预期时间。

## 验证（我来跑）
- 微基准
- `q4d_bench`：T=1 输出文本与改动前逐字节相同
- `bench/m4_suite.sh`：每组都要 SPEC == GREEDY、GPU == GREEDY
- `bench/nsys_verify.sh`：查看分项耗时
