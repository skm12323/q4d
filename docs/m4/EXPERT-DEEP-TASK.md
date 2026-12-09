# 任务：加快深验证（T = 5..13）的专家 kernel（P4）

只写代码，不要连服务器（这里没有 GPU；编译、对拍、计时由我在 RTX 5090 上做）。在你的 worktree 里完成，回复里列出改动、设计、预期收益、我要跑的命令。

## 背景
- 深验证供后缀查找草稿使用，T=13 最常见。专家部分走 `engine/src/q4d/gemv.cu` 的 `k_expert_gemv_deep<MAX_T, DOWN, KT>`（`launch_expert_deep`，桶 MAX_T = 8 / 13），由 `gemv2_expert_batch` 在 T ≥ 5 且 `plan.v3` 时调用。调用方：`decode_verify.cpp` 的 `deep_moe` 分支（`deep_gu_[il][T]`、`deep_down_[il][T]`，并集表 `UMAX = 8T`，路由 `gate_router` 深分支写 `u_ids_ / u_map_ / u_w_`；down 前有 `swiglu_umap`）。
- 实测（12-09，固定窗口，`Q4D_VERIFY_BENCH`，无 PDL 时 kernel 合计）：T=13 专家深窗 4876 µs / 40 层（gate/up + down），T=8 2722，T=5 约 1973；T=1 普通专家 kernel 754 µs。
- 每层并集专家数（路由统计）：T=5 23.3，T=8 33.5，T=9 37.5，T=13 44.7。按每专家 gate+up+down 约 1.95 MB、共享专家约 3.3 MB 估，T=13 每次验证读约 3.6 GB 专家权重 → 只有约 0.74 TB/s（5090 峰值约 1.8 TB/s）。
- **关键现象**：T=12→13 并集只多 1.8 个专家，验证却多约 1.2 ms（专家部分约 +600 µs）。说明每个"命中行"的指令开销是大头，而不是读权重。每个路由专家平均只命中约 2.3 行，共享专家命中全部 T 行。
- Codex 上一轮审查（`docs/attempts/deepcost-review-astra.md` 第三节"专家整窗"）列过的候选：
  1. 同一份 `umap` 被每个条带的每个 warp 重复扫描还原命中行（4 段 ballot + `__fns`）；路由器可以直接产出每槽 13 位行掩码。
  2. 整窗一次 launch 有大量空槽 CTA（T=13 时 104 个路由槽里约 60 个空），每个空 CTA 仍要调度、`pdl_sync`、查 job。
  3. 低命中专家也要承担 MAX_T=13 桶的资源（`sum[13]`、SMEM 预留）；可试 nh=1/2/≤4 的轻量路径。
  4. 共享专家在 T > 8 时后 5 行走 `x_glob` 慢路径。
  5. 实测寄存器 / local / 活跃 warp 未核实。

## 要做的
降低 T = 5..13 专家部分的耗时，目标 T=13 专家部分 ≤ 3.5 ms（现约 4.9 ms，无 PDL 口径），T=8 ≤ 2.2 ms。方向不限，例如：
- 减少每命中行的指令（激活解包、scale 乘法、浮点转换的复用；一次权重解量化服务多个命中行）；
- 路由端产出行掩码 / 紧凑的活跃槽列表，专家端按活跃槽发 CTA（固定 worker 网格读设备端计数，或压缩任务表），去掉空槽开销；
- 按命中数分桶（轻量实例给 nh 小的专家，大实例给共享专家 / 热专家）；
- 共享专家单独的完整激活 tile。
如果需要改路由器（`kernels.cu` 的 `k_gate_router3_deep` 是现在的默认深路由，`k_gate_router2_deep` 是旧版），可以改，但路由结果（ids、权重、并集顺序）必须不变。

## 约束
- **逐位一致**：每个专家输出行的累加顺序、lane 分工、超块遍历顺序、`warp_sum`、共享专家 `WPR=2` 合并、`__fmul_rn` 路由权重乘法都必须与现在（= T=1 路径）完全相同。`Q4D_VERIFY_CHECK=1`（T=1..13 logits / 隐藏状态 / 所有前缀提交逐位对拍）必须通过。不能用 mma 或改变整数/浮点运算次序。
- T ≤ 4 的浅路径不能变慢（不要动 `launch_expert<1..4>` 和 `k_expert_gemv`，除非证明不变慢）。
- 可被 CUDA graph 捕获；PDL 照现有写法（权重预取可在 `pdl_sync` 前，动态数据在其后）。
- 保留开关回退到现有深窗 kernel（例如 `Q4D_EXPERT_DEEP_OLD=1`）。
- 注意 `Q4D_FUSE=1` + `Q4D_EXPERT_V3=0` 回退组合刚修过（`decode_verify.cpp` 里 `!dn.plan.fuse_swiglu || !dn.plan.v3` 时先跑 SwiGLU），不要破坏。
- 说明新增模板实例数、动态 SMEM 与寄存器预期。

## 验证（我来跑）
- `Q4D_VERIFY_CHECK=1 engine/build/q4d_spec $M 64 3 @/tmp/agentp/agent_edit_0.txt`（逐位对拍）
- `Q4D_VERIFY_BENCH=40 engine/build/q4d_spec $M 64 3 @/tmp/agentp/agent_edit_0.txt`（各 T 验证中位数，含平均并集）
- nsys 无 PDL 按 kernel 分项（`k_expert_gemv_deep` 等的 T=13 合计）
- `bench/agent24.sh /tmp/agentp /tmp/agent_out 1024`、`bench/adapt24.sh`（端到端，现 781.9 / 613.2 / 712.0 与 514.8 / 403.9 / 407.6）
