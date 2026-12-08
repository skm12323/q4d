# 任务：专家 GEMV 搬运流水线提速（P3b）

只写代码，不要连服务器（这里没有 GPU；编译、对拍、计时由我在 RTX 5090 上做）。在你的 worktree 里完成，回复里列出改动、设计、预期时间、我要跑的命令。

## 先读
- `engine/src/q4d/gemv.cu`：`k_expert_gemv`、`expert_stripe`、`dp_expert_v3`、`expert_pack_up`、`expert_cache_down`、`expert_copy`（cp.async.bulk + mbarrier）、`make_expert_gemv_plan`、`launch_expert`。
- `engine/src/q4d/gemv.hpp`：`Gemv2Args`（含新加的 `umap`：验证时只算命中行）、`ExpertGemvPlan`。
- `engine/src/q4d/decode.cpp`（T=1 的 MoE 表 `b2_gu_` / `b2_down_`）、`decode_verify.cpp`（验证并集表 `bvt_gu_[T]` / `bvt_down_[T]`）。
- `engine/tools/expert_bench.cpp`：微基准（40 层，每层 8T 个专家 + 共享专家，比较"old"与当前路径的输出逐位是否相同）。
- `docs/attempts/expert-gemv-ncu.md`、`docs/attempts/expertv3-sol.md`、`docs/M4-PROGRESS.md` 的"降多行验证成本"和 P3b 两节。

## 现状
- 一个 block（256 线程、8 warp）负责一个专家 job 的一个条带；条带内按 TILE 行（gate/up 8 行、down 16 行）一块，用 `cp.async.bulk` 搬进共享内存，**只有两级缓冲**。每个 warp 算一行，lane 的分工和累加顺序固定。
- 条带数由 `make_expert_gemv_plan` 按 SM 数估算；T=1 每层约 9 个 job（8 路由 + 共享），验证并集表更多。
- 微基准（µs/层，T=1..4；并集按最坏情况 8T 个不同专家）：
  - gate/up Q4_K：11.9 / 19.2 / 25.9 / 36.5；Q5_K：12.3 / 22.2 / 29.9 / 39.8；
  - down Q5_K：7.25 / 14.2 / 22.6 / 32.2；Q6_K：7.73 / 15.1 / 22.3 / 30.6。
- **带宽**：T=1 gate/up Q4_K 每层读约 11.6 MB（8 个路由专家 9.4 MB + 共享 2.2 MB），11.9 µs，约 0.97 TB/s；down Q5_K 约 6.9 MB / 7.25 µs，约 0.95 TB/s。本卡流式读取实测上限约 1.6 TB/s（LM head 达到 1.63）。
- 之前的 ncu：T=1 时只读不算的版本每层也要 15.1 µs（gate/up+down 合计，对比按带宽约 11.5 µs）；T=3 时 MIO Throttle 为主、DRAM 36%。结论是瓶颈在搬运结构（在途字节数、块数、流水深度、尾部），不在点积指令。

## 目标
把专家 kernel 在 T=1..4 的带宽效率从约 60% 提到 ≥ 80%（约 1.3 TB/s 以上）。参考：T=1 gate/up Q4_K ≤ 9 µs/层，down Q5_K ≤ 5.5 µs/层；T=4 相应按字节比例下降。每 µs/层乘以 40 层就是每步的节省。

可以尝试（不限于）：
- 更深的流水线（3–4 级缓冲）、更大的 TILE、每块多份在途搬运；
- 条带 / 块数 / 每 SM 驻留块数的重新划分，减少尾部（最后一波块不满）；
- 一个块跨多个专家或多个条带地连续搬运（持久化的块按任务表领取工作），使搬运永不停顿；
- 合并 gate 与 up 的搬运（同一专家的两份矩阵）；
- 减少每个 tile 的同步（`__syncthreads`、`fence.proxy.async`）。

## 约束（必须）
1. **逐位相同**：每个输出行的算术必须与当前版本完全一致——同一个 warp 内 lane 的分工、`dp_expert_v3` / `dp_q8_0` 里按块的累加顺序、`warp_sum`、`y_scale` 的乘法都不变。这样 T=1 与验证第 r 行逐位一致，`expert_bench` 的 bitwise 列全部 PASS，解码输出与当前版本逐字相同。只允许改数据搬运、任务划分、共享内存布局和调度。
2. 保留 `umap` 命中行的逻辑（验证时只算命中行）和 `skip_neg`（空槽跳过）。
3. 可被 CUDA graph 捕获，PDL 照现有写法（`pdl_sync` 之前只能做不依赖上游的事；注意：等待中的块会占着 SM，之前 up_mix 的实验里提前占资源反而拖慢了前一个 kernel）。
4. 用环境变量 `Q4D_EXPERT_PIPE=0` 回退到当前实现，方便我 A/B。

## 验证（我来跑）
- `engine/build/expert_bench`：各阶段 T=1..4 的 µs/层与 bitwise。
- `bench/m4_suite.sh engine/build/q4d_spec A`：GPU == GREEDY，验证 / 草稿时间。
- `bench/adapt24.sh`：24 条提示速度。
- 必要时 nsys：`bench/nsys_verify.sh`。
