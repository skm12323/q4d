# 任务：MTP 追赶与下一轮第 1 步草稿合并成一次多行前向（P3a ③）

只写代码，不要连服务器（这里没有 GPU；编译、对拍、计时由我在 RTX 5090 上做）。在你的 worktree 里完成，回复里列出改动、设计、预期收益、我要跑的命令。

## 先读
- `engine/src/q4d/spec_loop.cpp`：`SpecLoop::capture()`，GPU 常驻循环的整轮结构（WHILE 节点；草稿 IF；验证 T=2..4 的 IF；`spec_accept`；追赶 IF(a ≥ i)）。
- `engine/src/q4d/mtp.cpp / mtp.hpp`：`Mtp::forward(with_head)`，单行 MTP 前向（eh_proj → HC → QSA（自有 KV 和索引器缓存，base 为空）→ HC → MoE → HC → 头 → argmax_prob）。
- `engine/src/q4d/decode_verify.cpp`：主模型的多行验证 `verify_forward(T)`，里面有你可以照搬的多行算子：`hc_mix_v` / `HcRows`、`gemv2_batch(..., T)`、`idx_prep/idx_score/idx_select(..., T)`、`qsa_prep/qsa_attn(..., T)`（多行因果）、`gate_router(..., T)` + 按 T 的 MoE 并集表 `bvt_gu_[t][il]` / `bvt_down_[t][il]`、`hc_combine_ss(..., HcRows)`。
- `engine/src/q4d/spec_kernels.cu`：`adapt_reset`、`set_draft_cond`、`set_catchup_conds`、`select_rows`、`spec_accept`。
- `docs/M4-PROGRESS.md` 的 P2b（自适应深度）一节。

## 现状
每轮：
1. 草稿第 0 步：MTP 在位置 P 处理 (x, hprev)，hprev 是上一轮被接受行的主模型隐藏状态；第 k 步用 (draft[k-1], MTP 自己的 R) 链式，第 1、2 步包在 IF（累乘概率 ≥ td）里。
2. 验证 T 行，`spec_accept` 得到接受数 a，写新 token 到 `d_x_`。
3. 追赶：位置 P+1..P+a 各跑一次不带头的 MTP（第 i 步输入 (draft[i-1], hrow(i-1))），用主模型真实的隐藏状态重写 MTP 的 KV。第 i 步包在 IF(a ≥ i) 里。
4. 下一轮第 0 步：位置 P+a+1，输入 (x_new, hrow(a))。

实测（GPU 循环内）：草稿一步约 204 µs，追赶一步约 121 µs。代码类平均 a ≈ 1.8，散文约 1.0。

## 要做的
把"3 + 下一轮的 4"合成**一次 R = a+1 行的 MTP 前向**：
- 第 r 行（r = 0..a）在位置 P+1+r，输入 token = (r < a ? draft[r] : x_new)，h = hrow(r)（`dec_.hrow_dev(r)`，行距 HC × N_EMBD）。
- 注意力在 R 行之间因果（第 r 行看得到位置 ≤ P+1+r 的 KV，包括本次前面几行刚写的）。
- 只有最后一行（r = a）算头、argmax_prob，输出到 `d_draft_[0]` / `d_probs_[0]`，作为下一轮的第 0 步草稿。
- a 在设备上：按 a = 0..D 各捕获一份 R = a+1 的子图，用 IF(a == j) 选择（R = 1 时就是现在的单行草稿第 0 步）。
- 下一轮的草稿循环从第 1 步开始（第 0 步已经有了）。第一轮的第 0 步在 WHILE 之前单独做一次。
- `adapt_reset` 不能清掉已经算好的 draft[0] / probs[0]；`spec_accept` 读 draft 的时机不变（合并的前向在 accept 之后才跑，并且先读 draft[0..a-1] 作输入、最后才写 draft[0]，要保证这个顺序）。
- 多行版的 MTP 算子：照搬主模型验证的多行实现（HC、gemv2 多行、QSA 多行因果、gate_router + 按 R 的 MoE 并集表）。MTP 有自己的 KV / 索引器缓存（`kv_k_`、`kv_v_`、`idx_`，按位置索引，base 为空）。
- 主机路径（非 GPU 循环）和 `Q4D_NO_GPULOOP` 保持不变。加开关 `Q4D_MTP_MERGE=0` 回退到现在的结构。

## 约束
1. **投机 == 贪心不受影响**：MTP 只决定草稿，最终输出由主模型验证决定。但要求**每一行的 MTP 结果与单行前向逐位相同**（同样的归约顺序，不随 R 变化），这样接受率和现在完全一致，我可以直接比较每轮 token 数。如果某个算子做不到逐位一致，说明原因和影响。
2. 可被 CUDA graph 捕获；PDL 照现有写法。
3. 上下文 > 2051 时 MTP 的索引器选块要和单行一致（多行时每行各自的可见范围）。

## 预期
每轮省掉 a 次追赶（各约 121 µs），换成多行前向每多一行的增量（估计 40–60 µs）。代码类每轮约 −120 µs（约 +2.3%），散文约 −70 µs（约 +1.4%）。请给出你的估计。

## 验证（我来跑）
- `bench/m4_suite.sh engine/build/q4d_spec A`：GPU == GREEDY、每轮 token 数与合并前相同、草稿 / 追赶时间。
- `bench/adapt24.sh`：24 条提示速度。
- `bench/long_ctx.sh`：长上下文（MTP 索引器生效）GPU == GREEDY。
