# 任务：专家 GEMV 结构性重写（v2）

为 Qwen4-35B-A3B 自研 decode 引擎重写 MoE 专家形状的 int8 GEMV。只写代码，不要连接服务器（你这里没有 GPU，编译、测试、ncu 由我在 RTX 5090 上做）。
在你的 git worktree 里完成，最后在回复里列出改动文件、设计说明与我要跑的命令。

## 先读
- `docs/attempts/expert-gemv-ncu.md`：**ncu 实测结论（最重要）**。
- `docs/attempts/expert-gemv-comparison.md`：上一轮（v1）两版对比与有效/无效的做法。
- `engine/src/q4d/gemv.cu`、`gemv.hpp`、`gemv.cuh`：当前 `k_gemv2`（默认路径：K-quant 每 warp 逐行循环 4/2 行、`__launch_bounds__(256, 8)`、PDL）。
- `engine/src/q4d/decode.cpp`（`build_batches`、T=1）、`engine/src/q4d/decode_verify.cpp`（verify 的 MoE 并集表，`skip_neg`、逐列路由权重）、
  `engine/src/q4d/mtp.cpp`（MTP 层也用同样的 gemv2 批）。
- `engine/microbench/bw_stream.cu`：M0 的 TMA（`cp.async.bulk` + mbarrier）流式基准，实测 1.59–1.69 TB/s，可以参考其 PTX 封装。
- `engine/microbench/gemv2_bench.cu`：基准与正确性（`stream` 模式 = 16 层逐层连续发射，每层 gate_up + down 的稳态时间；`GEMV2_DUMP` 导出单列结果做跨版本逐位比对）。

## ncu 结论摘要
- T=1：down 14.8 µs、gate_up 20.4 µs；DRAM 吞吐只有 27–33%，L1/TEX 58–62%；主要停顿 long scoreboard（等全局读），每条指令间隔 17.5 周期；
  每调度器只有 0.84 个可发射 warp；寄存器 54 → 每 SM 4 块；1.13 wave（尾波）。
- stream 模式每层 gate_up+down：当前 21.1 µs；**同样访存结构只读不算 15.1 µs**；带宽下限 ~11.5 µs（18.6 MB / 1.6 TB/s）。
- 无效尝试：超块在外 + 激活跨行复用（L1 降到 48%，时间不变）；每 warp 预取自己的行到 L2（更慢）；v1 的 cp.async 进 smem 版（无提速）。

## 形状（每层）
- gate_up 批：8×gate + 8×up（Q4_K，in 2048、out 512，`mat_ids[slot]` 选专家，144B/超块，行 1152B）+ 共享 gate/up（Q8_0 2048→512，行 2176B）+ 共享门控 `gate_inp_sh`（out 1）。
- down 批：8× Q5_K（in 512、out 2048，176B/超块，行 352B，`y_scale` 路由权重）+ 共享 down（Q8_0 512→2048，行 544B）。
- verify（T = 2..4 列）：并集表 32 槽 × gate/up/down，`skip_neg = 1`，典型 14–20 个有效槽。
- 所有这些行长都是 16B 的倍数，张量基址 32B 对齐（GGUF），专家矩阵步长 `mat_bytes` 也是 16B 倍数（请在入口检查，不满足时回退旧路径）。

## 要求
1. **目标**：stream 模式每层 gate_up+down T=1 ≤ 14 µs（理想接近 12 µs），T=2..4 增长尽量小。
2. **批不变（硬性）**：第 t 列结果与 T 无关、逐位相同（bench `bits OK`）。
3. **数值**：`rel_L2 ≤ 1e-4`。**强烈希望与当前 gemv2 逐位相同**（每行每 lane 的元素分工、超块累加顺序、FP32 运算、warp 归约顺序不变；Q8_0 in=2048 是两个 warp 分一行再经 smem 合并，也要保持）。
   这样 decode 不必重新对齐 llama.cpp。如果做不到，必须在回复里说明改变了什么。
4. **接口**：现有 `Gemv2Args` / `gemv2` / `gemv2_batch` / `gemv2_blocks` 的行为对其他形状保持不变（可加字段与新入口，默认旧行为）。
   新路径可以要求主机预先生成"tile 表"等静态辅助数据（job 表是静态的，只有 `mat_ids` 在设备上），给出 `make_*` 辅助函数，并说明我在 decode / verify / MTP 里怎么接入。
5. **PDL**：用 `q4d_launch` 发射；wait 之前只能读静态表与稠密权重；`mat_ids` / `qx` / `y` / `y_scale` 在 wait 之后。
6. **基准**：在 `gemv2_bench.cu` 给新路径加入口（stream 模式与 gate_up / down case 都能选新旧路径，例如环境变量），保留 `bits` / `rel_L2` / `GEMV2_DUMP`。
7. 代码风格与现有文件一致（中文注释简洁，说明设计取舍）。

## 可以考虑的方向（不限）
- 持久化网格（~SM 数 × k 个块），每块循环处理一串 tile（tile = 某 job 的连续若干行，专家矩阵的行是连续的）；
- TMA 1D bulk copy（`cp.async.bulk` + mbarrier）多级流水把 tile 搬进 smem，计算与搬运重叠（M0 已验证这条路能到 1.6+ TB/s）；
- 计算从 smem 读权重（每 lane 的元素分工不变即可逐位相同）；尺度在 smem 里预解包；激活放 smem / 寄存器；
- 按 wave 大小定网格，消除尾波；寄存器预算与驻留块数的权衡。

## 输出
改动的文件；线程映射与流水设计、smem 用量、预期时间、是否与旧版逐位相同、已知风险、接入 decode/verify/MTP 的方法、我要在服务器上跑的命令。
